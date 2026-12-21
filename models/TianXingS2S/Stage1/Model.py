"""TianXing-S2S Stage1: VQ-VAE codec bank training stage."""

import torch

from ...Model_system import System
from ..TianXing_model import CodecBank


class CodecStage(System):
    def get_model(self):
        return CodecBank(self.configs)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.configs.learning_rate,
            weight_decay=self.configs.weight_decay,
        )
        self._last_configured_optimizer = optimizer
        scheduler_type = getattr(self.configs, "tianxing_lr_scheduler", "cosine")
        if scheduler_type == "cosine":
            eta_min = float(getattr(self.configs, "tianxing_min_lr", 5e-6))
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, int(self.configs.epoch)), eta_min=eta_min
            )
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        if scheduler_type in (None, "none"):
            return optimizer
        raise ValueError(f"Unsupported TianXing-S2S Stage1 scheduler: {scheduler_type!r}")

    def forward(self, batch_x, batch_y=None, **kwargs):
        reconstructed = self.model(batch_x)
        start, end = self.label_idx
        return reconstructed[:, :, start:end]

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        frames = torch.cat((x, y), dim=1) if y.shape[2] == x.shape[2] else x
        max_frames = int(getattr(self.configs, "tianxing_codec_train_frames", 4))
        if max_frames > 0 and frames.shape[1] > max_frames:
            indices = torch.randperm(frames.shape[1], device=frames.device)[:max_frames]
            frames = frames[:, indices]
        loss, _ = self.model.reconstruction_loss(frames)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        loss, output = self.model.reconstruction_loss(target)
        start, end = self.label_idx
        return {
            "val_loss": loss.detach(),
            "batch_size": target.shape[0],
            "output": output[:, :, start:end].detach(),
            "label": target[:, :, start:end].detach(),
        }

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


Model = CodecStage
