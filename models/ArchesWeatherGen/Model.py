"""Multi-STL deterministic and residual-flow training stages for surface forecasts."""

import torch

from models.ensemble import latitude_weights, rollout_ensemble

from ..Model_system import System
from ..stage_sources import FrozenStage, read_source, verify_source
from .Arches_model import ArchesResidual, SurfaceForecast
from .config import stage_name


class ArchesStage(System):
    def __init__(self, configs):
        variables = list(configs.out_category)
        if not variables or list(configs.in_category) != variables + list(configs.arches_static_variables):
            raise ValueError("ArchesWeather expects leading forecast variables followed by the static fields")
        if list(configs.label_idx) != [0, len(variables)] or list(configs.total_seq) != [2, 1]:
            raise ValueError("ArchesWeather expects two observations, one target and contiguous leading labels")
        self.channels = len(variables)
        super().__init__(configs)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, betas=(0.9, 0.98),
                                      weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            return {"optimizer": optimizer, "lr_scheduler": self.step_lr(optimizer, warmup_steps=5000 if stage_name(self.configs.train_stage) == "Stage1" else 500)}
        return optimizer

    def _targets(self, y):
        return y[:, :, :self.channels]

    def _sample_full_block(self, x, steps, generator):
        forecast = self._forecast_block(x, steps, generator)
        return torch.cat((forecast, x[:, -1:, self.channels:]), dim=2)

    def _ensemble(self, x, frames, members, steps, generator):
        output = rollout_ensemble(
            x, self._sample_full_block, history_frames=2, block_frames=1,
            frames=frames, members=members, steps=steps, generator=generator,
        )
        return output[:, :, :, :self.channels]


class ForecastStage(ArchesStage):
    def get_model(self):
        return SurfaceForecast(self.configs)

    def _forecast_block(self, x, steps, generator):
        return self.model(x)

    def forward(self, batch_x, batch_y=None, *, frames=None):
        return self._ensemble(batch_x, self.test_seq if frames is None else frames, 1, 1, None)[:, 0]

    def _loss(self, x, target):
        output = self.model(x)
        loss = ((output.float() - target).square() * latitude_weights(target)).mean()
        return loss, output

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss, _ = self._loss(x, self._targets(y))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        target = self._targets(y)
        loss, output = self._loss(x, target)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": target}


class ResidualStage(ArchesStage):
    source_prefix = "model.source."

    def get_model(self):
        cfg = self.configs
        role = "ArchesWeatherGen forecast"
        project, source, path, signature = read_source(cfg, cfg.arches_forecast_project, role, match_sequence=True)
        if source["load_model"].lower() != "archesweathergen" or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("ArchesWeatherGen requires an ArchesWeatherGen Stage1 forecast project")
        if source["arches_static_variables"] != cfg.arches_static_variables or source["data_stride"] != cfg.data_stride:
            raise ValueError("ArchesWeatherGen Stage1 and Stage2 require the same static fields and cadence")
        forecast = FrozenStage(project, SurfaceForecast)
        verify_source(project, path, signature, role)
        self.forecast_signature = signature
        return ArchesResidual(forecast, cfg)

    def _forecast_block(self, x, steps, generator):
        return self.model.sample_block(x, steps, generator)

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, self._targets(y))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        cfg = self.configs
        target = self._targets(y)
        world_size = self._trainer.world_size if self._trainer is not None else 1
        generator = torch.Generator(device=x.device).manual_seed(cfg.seed + world_size * batch_idx + self.global_rank)
        loss = self.model.training_loss(x, target, generator=generator)
        output = self.sample_ensemble(
            x, frames=target.shape[1], members=cfg.arches_validation_members,
            steps=cfg.arches_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": target}

    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return self._ensemble(
            x, self.test_seq if frames is None else frames,
            cfg.arches_members if members is None else members, cfg.arches_steps if steps is None else steps,
            generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["arches_forecast_signature"] = self.forecast_signature
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("arches_forecast_signature") != self.forecast_signature:
            raise ValueError("ArchesWeatherGen checkpoint requires its original Stage1 forecast project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )
