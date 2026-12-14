"""Multi-STL adapter for DiffWind's frozen deterministic forecast and error model."""

import torch

from models.ensemble import rollout_ensemble

from ..Model_system import System
from ..stage_sources import load_frozen_stage
from .DiffWind_model import ForecastErrors


class Model(System):
    source_prefix = "model.backbone."

    def get_model(self):
        cfg = self.configs
        variables = list(cfg.in_category)
        if variables not in (["w10"], ["w10_speed"]) or list(cfg.out_category) != variables:
            raise ValueError("DiffWind expects matching wind-speed inputs and targets")
        if list(cfg.label_idx) != [0, 1] or cfg.std_method != "z_score" or min(cfg.total_seq) < 1:
            raise ValueError("DiffWind requires contiguous wind-speed labels and z-score standardization")
        backbone, signature = load_frozen_stage(cfg, cfg.diffwind_backbone_project, "backbone", "DiffWind")
        if backbone.obj_configs.data_stride != cfg.data_stride:
            raise ValueError("DiffWind backbone and diffusion must have the same data stride")
        self.backbone_signature = signature
        return ForecastErrors(backbone, cfg)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.denoiser.parameters(), lr=self.configs.learning_rate,
            weight_decay=self.configs.weight_decay, betas=(0.9, 0.99),
        )
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            return {"optimizer": optimizer, "lr_scheduler": self.step_lr(optimizer, warmup_steps=1000)}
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
        loss = self.model.training_loss(x, y, generator=generator)
        output = self.sample_ensemble(
            x, frames=y.shape[1], members=cfg.diffwind_validation_members,
            steps=cfg.diffwind_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y}

    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return rollout_ensemble(
            x, self.model.sample_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.diffwind_members if members is None else members,
            steps=cfg.diffwind_steps if steps is None else steps, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["diffwind_backbone_signature"] = self.backbone_signature
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("diffwind_backbone_signature") != self.backbone_signature:
            raise ValueError("DiffWind checkpoint requires its original deterministic source project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )
