"""Multi-STL stages for native TianXing-S2S codecs and daily forecasts."""

from argparse import Namespace

import torch

from ..Model_system import System
from ..stage_sources import FrozenStage, read_source, verify_source
from .config import stage_name
from .schema import FIELD_NAMES, LATENT_NAMES, PUBLISHED_FIELDS
from .TianXing_model import CodecBank, DailyDiffusion


class CodecStage(System):
    def get_model(self):
        cfg = self.configs
        if tuple(cfg.in_category) != FIELD_NAMES or tuple(cfg.out_category) != FIELD_NAMES:
            raise ValueError("TianXing-S2S VQ stage needs all native physical field channels in order")
        return CodecBank(cfg)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.configs.learning_rate,
                                      weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.configs.epoch, eta_min=5e-6)
            return {"optimizer": optimizer, "lr_scheduler": scheduler}
        return optimizer

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(batch_x)

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss, _ = self.model.reconstruction_loss(torch.cat((x, y), dim=1))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        loss, output = self.model.reconstruction_loss(target)
        return {"val_loss": loss.detach(), "batch_size": target.shape[0], "output": output, "label": target}

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


class DiffusionStage(System):
    source_prefix = "model.codec."

    def get_model(self):
        cfg = self.configs
        fields = tuple(cfg.in_category)
        output = tuple(cfg.out_category)
        if list(cfg.total_seq) != [2, 1] or list(cfg.label_idx) != [0, len(output)]:
            raise ValueError("TianXing-S2S expects a two-day history and contiguous one-day targets")
        if fields == LATENT_NAMES and output == LATENT_NAMES:
            self.codec_signature = None
            return DailyDiffusion(cfg)
        if fields != FIELD_NAMES or output != FIELD_NAMES[:PUBLISHED_FIELDS]:
            raise ValueError("TianXing-S2S expects the full native latent or physical field channel order")

        # The reconstruction stage reports all input channels. Forecast metrics
        # use the 71 published output channels, while source checks use all 81.
        stats = cfg.std_params["dataset"]
        source_cfg = Namespace(**{**vars(cfg), "out_category": list(FIELD_NAMES),
                                  "std_params": {"dataset": stats, "metric": {key: [value] for key, value in stats.items()}}})
        role = "TianXing-S2S codecs"
        project, source, path, signature = read_source(
            source_cfg, cfg.tianxing_codec_project, role, match_sequence=False,
        )
        if source["load_model"].lower() != "tianxing_s2s" or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("TianXing-S2S field diffusion requires its Stage1 VQ source")
        codec = FrozenStage(project, CodecBank)
        verify_source(project, path, signature, role)
        self.codec_signature = signature
        return DailyDiffusion(cfg, codec)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.denoiser.parameters() if parameter.requires_grad)
        decay, no_decay = [], []
        for parameter in params:
            (no_decay if parameter.ndim == 1 else decay).append(parameter)
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": self.configs.weight_decay}, {"params": no_decay, "weight_decay": 0}],
            lr=self.configs.learning_rate, betas=(0.9, 0.95),
        )
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            lr_config = self.step_lr(optimizer, warmup_steps=1500, min_factor=4e-6)
            return {"optimizer": optimizer, "lr_scheduler": lr_config}
        return optimizer

    def training_step(self, batch, batch_idx):
        history, target, metadata = self.unpack_batch(batch)
        loss = self.model.training_loss(history, self._calendar(metadata), target)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": history.shape[0]}

    def validation_step(self, batch, batch_idx):
        history, target, metadata = self.unpack_batch(batch)
        cfg = self.configs
        world_size = self._trainer.world_size if self._trainer is not None else 1
        generator = torch.Generator(device=history.device).manual_seed(cfg.seed + world_size * batch_idx + self.global_rank)
        loss = self.model.training_loss(history, self._calendar(metadata), target, generator)
        forecast = self.sample_ensemble(
            history, calendar=self._calendar(metadata), frames=target.shape[1], members=cfg.tianxing_validation_members,
            steps=cfg.tianxing_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": history.shape[0],
                "output": forecast, "label": target[:, :, :self.label_idx[1]]}

    @staticmethod
    def _calendar(metadata):
        if "calendar" not in metadata:
            raise ValueError("TianXing-S2S Stage2 requires [B,T,2] calendar metadata")
        return metadata["calendar"]

    def sample_ensemble(self, history, *, calendar, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return self.model.sample_ensemble(
            history, calendar, self.test_seq if frames is None else frames,
            cfg.tianxing_members if members is None else members,
            cfg.tianxing_steps if steps is None else steps, generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["tianxing_codec_signature"] = self.codec_signature
        if self.codec_signature is not None:
            checkpoint["state_dict"] = {
                key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
            }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("tianxing_codec_signature") != self.codec_signature:
            raise ValueError("TianXing-S2S checkpoint requires its original input mode and VQ source")
        if self.codec_signature is not None:
            checkpoint["state_dict"].update(
                (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
            )
