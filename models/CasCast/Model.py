"""Multi-STL Stage3 adapter for the CasCast probabilistic cascade."""

import torch

from models.ensemble import rollout_ensemble

from ..Model_system import System
from ..stage_sources import load_frozen_stage
from .CasCast_model import Cascade


class Model(System):
    _source_prefixes = ("model.backbone.", "model.codec.")

    def get_model(self):
        cfg = self.configs
        if list(cfg.in_category) != list(cfg.out_category) or list(cfg.label_idx) != [0, len(cfg.out_category)]:
            raise ValueError("CasCast requires matching input and output variables in the same order")
        backbone, forecast_signature = load_frozen_stage(cfg, cfg.cascast_backbone_project, "backbone", "CasCast")
        codec, codec_signature = load_frozen_stage(cfg, cfg.cascast_codec_project, "codec", "CasCast")
        self.source_signatures = {"backbone": forecast_signature, "codec": codec_signature}
        return Cascade(backbone, codec, cfg)

    def configure_optimizers(self):
        cfg = self.configs
        optimizer = torch.optim.AdamW(
            self.model.diffusion.parameters(), lr=cfg.learning_rate, betas=(0.9, 0.95), weight_decay=cfg.weight_decay,
        )
        self._last_configured_optimizer = optimizer
        if getattr(cfg, "published_lr", False):
            warmup = round(0.1 * self.optimizer_steps() / self.trainer.max_epochs)
            lr_factor = 1e-5 / cfg.learning_rate
            lr_config = self.step_lr(optimizer, warmup_steps=warmup, start_factor=lr_factor, min_factor=lr_factor)
            return {"optimizer": optimizer, "lr_scheduler": lr_config}
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epoch, eta_min=1e-5)
        return {"optimizer": optimizer, "lr_scheduler": scheduler}

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, y)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        cfg = self.configs
        world_size = self._trainer.world_size if self._trainer is not None else 1
        generator = torch.Generator(device=x.device).manual_seed(cfg.seed + world_size * batch_idx + self.global_rank)
        loss = self.model.training_loss(x, y, generator=generator, drop_condition=False)
        output = self.sample_ensemble(x, frames=y.shape[1], members=cfg.cascast_validation_members,
                                      steps=cfg.cascast_validation_steps, generator=generator).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y}

    @torch.no_grad()
    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return rollout_ensemble(
            x, self.model.forecast_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.cascast_members if members is None else members,
            steps=cfg.cascast_steps if steps is None else steps, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["cascast_source_signatures"] = self.source_signatures
        checkpoint["state_dict"] = {
            name: value for name, value in checkpoint["state_dict"].items()
            if not name.startswith(self._source_prefixes)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("cascast_source_signatures") != self.source_signatures:
            raise ValueError("CasCast checkpoint requires its original backbone and codec source projects")
        checkpoint["state_dict"].update(
            (name, value) for name, value in self.state_dict().items() if name.startswith(self._source_prefixes)
        )
