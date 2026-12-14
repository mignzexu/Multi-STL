"""Multi-STL stages for Weather-RF's probabilistic codec and latent forecasts."""

import torch

from models.ensemble import rollout_ensemble

from ..Model_system import System
from ..stage_sources import FrozenStage, read_source, verify_source
from .config import ALIASES, stage_name
from .WeatherRF_model import FreudCodec, LatentFlow


class WeatherRFStage(System):
    def __init__(self, configs):
        if list(configs.in_category) != ["tp"] or list(configs.out_category) != ["tp"] or list(configs.label_idx) != [0, 1]:
            raise ValueError("Weather-RF WeatherBench mode expects only tp in inputs and labels")
        super().__init__(configs)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        return optimizer

    def validation_generator(self, x, batch_idx):
        world_size = self._trainer.world_size if self._trainer is not None else 1
        return torch.Generator(device=x.device).manual_seed(self.configs.seed + world_size * batch_idx + self.global_rank)


class CodecStage(WeatherRFStage):
    def get_model(self):
        return FreudCodec(self.configs)

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(torch.cat((x, y), dim=1))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    @torch.no_grad()
    def reconstruct(self, frames, members, steps, generator=None):
        if members < 1:
            raise ValueError("Weather-RF reconstruction requires at least one member")
        latent = self.model.encode(frames)
        return torch.stack([self.model.decode(latent, steps, generator) for _ in range(members)], dim=1)

    def forward(self, batch_x, batch_y=None, **kwargs):
        cfg = self.configs
        return self.reconstruct(batch_x, cfg.weather_rf_members, cfg.weather_rf_steps, **kwargs).mean(dim=1)

    def validation_step(self, batch, batch_idx):
        _, y, _ = self.unpack_batch(batch)
        cfg = self.configs
        generator = self.validation_generator(y, batch_idx)
        loss = self.model.training_loss(y, generator=generator)
        output = self.reconstruct(y, cfg.weather_rf_validation_members, cfg.weather_rf_validation_steps, generator).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": y.shape[0], "output": output, "label": y}

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


class ForecastStage(WeatherRFStage):
    source_prefix = "model.codec."

    def get_model(self):
        cfg = self.configs
        role = "Weather-RF FREUD"
        project, source, path, signature = read_source(cfg, cfg.weather_rf_codec_project, role, match_sequence=False)
        if source["load_model"].lower() not in ALIASES or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("Weather-RF forecasting requires a Weather-RF Stage1 project")
        codec = FrozenStage(project, FreudCodec)
        verify_source(project, path, signature, role)
        self.codec_signature = signature
        return LatentFlow(codec, cfg)

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, y)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        cfg = self.configs
        generator = self.validation_generator(x, batch_idx)
        loss = self.model.training_loss(x, y, generator=generator)
        output = self.sample_ensemble(
            x, frames=y.shape[1], members=cfg.weather_rf_validation_members,
            steps=cfg.weather_rf_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y}

    @torch.no_grad()
    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return rollout_ensemble(
            x, self.model.sample_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.weather_rf_members if members is None else members,
            steps=cfg.weather_rf_steps if steps is None else steps, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["weather_rf_codec_signature"] = self.codec_signature
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("weather_rf_codec_signature") != self.codec_signature:
            raise ValueError("Weather-RF checkpoint requires its original Stage1 FREUD project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )
