"""LaDCast Stage1: spherical-convolution DCAE training stage with relative LpLoss and PowerEMA."""

import torch

from ...Model_system import System
from ..LaDCast_model import SphericalCodec
from ..utils import latitude_weights, relative_l2_loss, resolve_static_channels


class CodecStage(System):
    def __init__(self, configs):
        resolve_static_channels(configs)
        self.out_slice = slice(*configs.label_idx)
        super().__init__(configs)

    def get_model(self):
        return SphericalCodec(self.configs)

    def configure_optimizers(self):
        cfg = self.configs
        params = (p for p in self.model.net.parameters() if p.requires_grad)
        optimizer = torch.optim.AdamW(
            params,
            lr=cfg.learning_rate,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=cfg.weight_decay,
        )
        self._last_configured_optimizer = optimizer
        optimizer.register_step_post_hook(lambda *_: self.model.update_ema())
        scheduler_type = getattr(cfg, "ladcast_lr_scheduler", "warmup_cosine")
        if scheduler_type == "warmup_cosine":
            warmup = int(getattr(cfg, "ladcast_lr_warmup_steps", 1000))
            lr_config = self.step_lr(optimizer, warmup_steps=warmup, start_factor=0.0, min_factor=0.0)
            return {"optimizer": optimizer, "lr_scheduler": lr_config}
        if scheduler_type in (None, "none"):
            return optimizer
        raise ValueError(f"Unsupported LaDCast Stage1 scheduler: {scheduler_type!r}")

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        limit = float(getattr(self.configs, "ladcast_grad_clip_norm", 1.0))
        if limit > 0:
            torch.nn.utils.clip_grad_norm_(self.model.net.parameters(), limit)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(batch_x)[:, :, self.out_slice]

    def _loss(self, frames, *, use_ema=None):
        prediction = self.model(frames, use_ema=use_ema)
        loss_type = str(getattr(self.configs, "ladcast_codec_loss", "lp")).lower()
        lat_weighted = bool(getattr(self.configs, "ladcast_lat_weighted_loss", True))
        if loss_type == "lp":
            loss = relative_l2_loss(prediction.flatten(0, 1), frames.flatten(0, 1), lat_weighted=lat_weighted)
        elif loss_type == "mse":
            sq = (prediction.float() - frames.float()).square()
            loss = (sq * latitude_weights(frames)).mean() if lat_weighted else sq.mean()
        else:
            raise ValueError(f"Unsupported ladcast_codec_loss {loss_type!r}; expected 'lp' or 'mse'")
        return loss, prediction[:, :, self.out_slice]

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        frames = torch.cat((x, y), dim=1) if y.shape[2] == x.shape[2] else x
        max_frames = int(getattr(self.configs, "ladcast_codec_train_frames", 4))
        if max_frames > 0 and frames.shape[1] > max_frames:
            indices = torch.randperm(frames.shape[1], device=frames.device)[:max_frames]
            frames = frames[:, indices]
        loss, _ = self._loss(frames, use_ema=False)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        loss, prediction = self._loss(target, use_ema=None)
        return {
            "val_loss": loss.detach(),
            "batch_size": target.shape[0],
            "output": prediction.detach(),
            "label": target[:, :, self.out_slice].detach(),
        }

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


Model = CodecStage
