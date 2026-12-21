"""TianXing-S2S Stage2: coupled optimal-transport latent diffusion stage."""

from argparse import Namespace

import torch

from ...Model_system import System
from ..config import stage_name
from ..schema import FIELD_NAMES, resolve_channel_schema
from ..TianXing_model import CodecBank, DailyDiffusion
from ..utils import FrozenStage, read_source, verify_source


class DiffusionStage(System):
    source_prefix = "model.codec."

    def get_model(self):
        cfg = self.configs
        schema = resolve_channel_schema(cfg, stage="Stage2")
        if schema.mode == "native_latent":
            self.codec_signature = None
            return DailyDiffusion(cfg)

        if schema.mode == "native_fields":
            # Native Stage1 evaluates all 81 fields; Stage2 evaluates the 71 published fields.
            stats = cfg.std_params["dataset"]
            source_cfg = Namespace(
                **{
                    **vars(cfg),
                    "out_category": list(FIELD_NAMES),
                    "std_params": {"dataset": stats, "metric": {key: [value] for key, value in stats.items()}},
                }
            )
        else:
            source_cfg = cfg

        role = "TianXing-S2S codecs"
        project, source, path, signature = read_source(
            source_cfg, cfg.tianxing_codec_project, role, match_sequence=False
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
            [
                {"params": decay, "weight_decay": self.configs.weight_decay},
                {"params": no_decay, "weight_decay": 0.0},
            ],
            lr=self.configs.learning_rate,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        self._last_configured_optimizer = optimizer
        scheduler_type = getattr(self.configs, "tianxing_lr_scheduler", "warmup_cosine")
        if scheduler_type == "warmup_cosine":
            warmup_steps = int(getattr(self.configs, "tianxing_lr_warmup_steps", 1500))
            min_factor = float(getattr(self.configs, "tianxing_min_lr_factor", 4e-6))
            lr_config = self.step_lr(optimizer, warmup_steps=warmup_steps, start_factor=0.0, min_factor=min_factor)
            return {"optimizer": optimizer, "lr_scheduler": lr_config}
        if scheduler_type in (None, "none"):
            return optimizer
        raise ValueError(f"Unsupported TianXing-S2S Stage2 scheduler: {scheduler_type!r}")

    def training_step(self, batch, batch_idx):
        history, target, metadata = self.unpack_batch(batch)
        loss = self.model.training_loss(history, self._calendar(metadata), target)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": history.shape[0]}

    def validation_step(self, batch, batch_idx):
        history, target, metadata = self.unpack_batch(batch)
        cfg = self.configs
        generator = torch.Generator(device=history.device).manual_seed(cfg.seed + batch_idx)
        calendar = self._calendar(metadata)
        loss = self.model.training_loss(history, calendar, target, generator)
        forecast = self.sample_ensemble(
            history,
            calendar=calendar,
            frames=target.shape[1],
            members=cfg.tianxing_validation_members,
            steps=cfg.tianxing_validation_steps,
            generator=generator,
        ).mean(dim=1)
        start, end = self.label_idx
        return {
            "val_loss": loss.detach(),
            "batch_size": history.shape[0],
            "output": forecast.detach(),
            "label": target[:, :, start:end].detach(),
        }

    def _calendar(self, metadata):
        if "calendar" in metadata:
            return metadata["calendar"]
        if self.model.schema.requires_calendar:
            raise ValueError("TianXing-S2S Stage2 requires [B,T,2] calendar metadata")
        return None

    def sample_ensemble(self, history, *, calendar=None, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return self.model.sample_ensemble(
            history,
            calendar,
            self.test_seq if frames is None else frames,
            cfg.tianxing_members if members is None else members,
            cfg.tianxing_steps if steps is None else steps,
            generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["tianxing_codec_signature"] = self.codec_signature
        if self.codec_signature is not None:
            checkpoint["state_dict"] = {
                key: value
                for key, value in checkpoint["state_dict"].items()
                if not key.startswith(self.source_prefix)
            }

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("tianxing_codec_signature") != self.codec_signature:
            raise ValueError("TianXing-S2S checkpoint requires its original input mode and VQ source")
        if self.codec_signature is not None:
            checkpoint["state_dict"].update(
                (key, value)
                for key, value in self.state_dict().items()
                if key.startswith(self.source_prefix)
            )


Model = DiffusionStage
