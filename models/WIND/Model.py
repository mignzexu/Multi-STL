"""Multi-STL adapter for the WIND surface video prior."""

import torch

from models.ensemble import rollout_ensemble

from ..Model_system import System
from .WIND_model import VideoPrior


class Model(System):
    def get_model(self):
        cfg = self.configs
        variables = list(cfg.out_category)
        if not variables or list(cfg.in_category) != variables + list(cfg.wind_static_variables):
            raise ValueError("WIND expects the forecast variables followed by its static fields")
        if list(cfg.label_idx) != [0, len(variables)] or min(cfg.total_seq) < 1:
            raise ValueError("WIND expects contiguous leading labels and positive sequence lengths")
        self.variables = len(variables)
        return VideoPrior(cfg)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.configs.learning_rate,
                                      weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            steps = self.optimizer_steps()
            warmup = round(5 * steps / self.trainer.max_epochs)
            lr_config = self.step_lr(
                optimizer, warmup_steps=warmup, min_factor=1e-6 / self.configs.learning_rate, step_offset=1,
            )
            return {"optimizer": optimizer, "lr_scheduler": lr_config}
        return optimizer

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, y)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        cfg = self.configs
        world_size = self._trainer.world_size if self._trainer is not None else 1
        generator = torch.Generator(device=x.device).manual_seed(cfg.seed + world_size * batch_idx + self.global_rank)
        loss = self.model.training_loss(x, y, generator)
        output = self.sample_ensemble(
            x, frames=y.shape[1], members=cfg.wind_validation_members, steps=cfg.wind_validation_steps,
            generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output,
                "label": y[:, :, :self.variables]}

    def _sample_full_block(self, x, steps, generator):
        forecast = self.model.sample_block(x, steps, generator)
        static = x[:, -1:, self.variables:].expand(-1, forecast.shape[1], -1, -1, -1)
        return torch.cat((forecast, static), dim=2)

    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        output = rollout_ensemble(
            x, self._sample_full_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.wind_members if members is None else members,
            steps=cfg.wind_steps if steps is None else steps,
            generator=generator,
        )
        return output[:, :, :, :self.variables]

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)
