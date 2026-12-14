"""Multi-STL training and point-forecast adapter for CEF ensembles."""

import torch

from ..Model_system import System
from .CEF_model import CEFNet


class Model(System):
    def __init__(self, configs):
        super().__init__(configs)
        expected = (self.model.direct_frames * self.model.frame_hours, self.model.channels)
        residual_std = getattr(configs, "cef_residual_std", None)
        if residual_std is not None:
            residual_std = torch.as_tensor(residual_std, dtype=torch.float32)
            if residual_std.shape != expected or not torch.all(torch.isfinite(residual_std) & (residual_std > 0)):
                raise ValueError(f"cef_residual_std must contain positive values with shape {expected}")
        self.register_buffer("residual_std", residual_std, persistent=False)

    def get_model(self):
        cfg = self.configs
        static = list(cfg.cef_static_variables)
        dynamic = list(cfg.out_category)
        if not dynamic or list(cfg.in_category) != dynamic + static:
            raise ValueError("CEF input must contain the forecast variables in output order, followed by the static fields")
        if list(cfg.label_idx) != [0, len(dynamic)]:
            raise ValueError("CEF dynamic labels must occupy the leading channels")
        model = CEFNet(
            channels=len(dynamic), static_channels=len(static), img_size=cfg.img_size,
            filters=cfg.cef_filters, frame_hours=cfg.cef_frame_hours, history_hours=cfg.cef_history_hours,
            direct_hours=cfg.cef_direct_hours, variant=cfg.cef_variant,
        )
        if self.pre_seq_length < model.history_frames or not 1 <= cfg.cef_train_lead_stride <= self.aft_seq_length <= model.direct_frames:
            raise ValueError("CEF history and targets do not fit the configured forecast schedule")
        return model

    def _targets(self, batch_y):
        return batch_y[:, :, self.label_idx[0]:self.label_idx[1]]

    def sample_ensemble(self, batch_x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        if members is None:
            members = 1 if cfg.cef_variant == "deterministic" else cfg.cef_members
        return self.model.sample(
            batch_x, frames=self.test_seq if frames is None else frames,
            members=members, steps=cfg.cef_sampling_steps if steps is None else steps,
            alpha=cfg.cef_alpha, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def configure_optimizers(self):
        cfg = self.configs
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(cfg, "published_lr", False):
            cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epoch)
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=0.001, total_iters=int(getattr(cfg, "lr_warmup_steps", 1000)),
            )
            return [optimizer], [
                {"scheduler": warmup, "interval": "step"},
                {"scheduler": cosine, "interval": "epoch"},
            ]
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epoch, eta_min=cfg.lr_min)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, self._targets(y), self.configs.cef_train_lead_stride, self.residual_std)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        target = self._targets(y)
        cfg = self.configs
        world_size = self._trainer.world_size if self._trainer is not None else 1
        generator = torch.Generator(device=x.device).manual_seed(cfg.seed + world_size * batch_idx + self.global_rank)
        loss = self.model.training_loss(x, target, cfg.cef_train_lead_stride, self.residual_std, generator)
        ensemble = self.sample_ensemble(
            x, frames=target.shape[1], steps=cfg.cef_validation_steps,
            members=1 if cfg.cef_variant == "deterministic" else cfg.cef_validation_members, generator=generator,
        )
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": ensemble.mean(dim=1), "label": target}


if __name__ == "__main__":
    from argparse import Namespace
    from tempfile import TemporaryDirectory

    from .config import CEF_Config

    torch.manual_seed(0)
    with TemporaryDirectory(prefix="cef-self-check-") as directory:
        options = CEF_Config().model_config
        options.update(cef_filters=4, cef_history_hours=1, cef_direct_hours=2,
                       cef_sampling_steps=2, cef_members=2, cef_static_variables=[])
        cfg = Namespace(**options, total_seq=[2, 2], test_seq=3, label_idx=[0, 1],
                        batch_size=1, in_category=["t2m"], out_category=["t2m"],
                        img_size=[8, 8], std_method="z_score",
                        std_params={"metric": {"mean": [[[[[0.0]]]]], "std": [[[[[1.0]]]]]}},
                        metrics=["mse"], threshold=[[]], obj_dir=directory, seed=0)
        model = Model(cfg)
        x, y = torch.randn(1, 2, 1, 8, 8), torch.randn(1, 2, 1, 8, 8)
        loss = model.training_step((x, y), 0)["loss"]
        loss.backward()
        assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0
                   for parameter in model.model.parameters())
        model.eval()
        assert model(x).shape == (1, 3, 1, 8, 8)
        assert model.sample_ensemble(x).shape == (1, 2, 3, 1, 8, 8)
        print("CEF training gradient and rolling ensemble shapes verified.")
