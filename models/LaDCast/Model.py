"""Multi-STL training stages for LaDCast DCAE and latent diffusion."""

import torch

from models.ensemble import latitude_weights

from ..Model_system import System
from ..stage_sources import FrozenStage, read_source, verify_source
from .config import stage_name
from .LaDCast_model import LatentEDM, SphericalCodec


class LaDCastStage(System):
    def __init__(self, configs):
        variables = list(configs.out_category)
        if not variables or list(configs.in_category) != variables + list(configs.ladcast_static_variables):
            raise ValueError("LaDCast expects the forecast variables followed by static fields")
        if list(configs.label_idx) != [0, len(variables)] or min(configs.total_seq) < 1:
            raise ValueError("LaDCast expects contiguous leading labels and positive sequence lengths")
        self.channels = len(variables)
        super().__init__(configs)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            return {"optimizer": optimizer, "lr_scheduler": self.step_lr(optimizer, warmup_steps=1000)}
        return optimizer


class CodecStage(LaDCastStage):
    def get_model(self):
        return SphericalCodec(self.configs)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(batch_x)[:, :, :self.channels]

    def _loss(self, frames):
        prediction = self.model(frames)
        loss = ((prediction.float() - frames).square() * latitude_weights(frames)).mean()
        return loss, prediction[:, :, :self.channels]

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss, _ = self._loss(torch.cat((x, y), dim=1))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        loss, prediction = self._loss(target)
        return {"val_loss": loss.detach(), "batch_size": target.shape[0],
                "output": prediction, "label": target[:, :, :self.channels]}

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


class DiffusionStage(LaDCastStage):
    source_prefix = "model.codec."

    def get_model(self):
        cfg = self.configs
        role = "LaDCast DCAE"
        project, source, path, signature = read_source(cfg, cfg.ladcast_codec_project, role, match_sequence=False)
        if source["load_model"].lower() != "ladcast" or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("LaDCast diffusion requires a LaDCast Stage1 DCAE project")
        if source["ladcast_static_variables"] != cfg.ladcast_static_variables:
            raise ValueError("LaDCast DCAE source must use the same static variables")
        codec = FrozenStage(project, SphericalCodec)
        verify_source(project, path, signature, role)
        self.codec_signature = signature
        return LatentEDM(codec, cfg)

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
            x, frames=y.shape[1], members=cfg.ladcast_validation_members,
            steps=cfg.ladcast_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y[:, :, :self.channels]}

    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return self.model.sample_ensemble(
            x, self.test_seq if frames is None else frames,
            cfg.ladcast_members if members is None else members,
            cfg.ladcast_steps if steps is None else steps,
            generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["ladcast_codec_signature"] = self.codec_signature
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("ladcast_codec_signature") != self.codec_signature:
            raise ValueError("LaDCast checkpoint requires its original Stage1 DCAE project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )
