"""LaDCast Stage2: frozen DCAE + 3D Transformer latent EDM diffusion stage."""

import torch

from ...Model_system import System
from ..config import stage_name
from ..LaDCast_model import LatentEDM, SphericalCodec
from ..utils import FrozenStage, read_source, resolve_static_channels, verify_source


class DiffusionStage(System):
    source_prefix = "model.codec."

    def __init__(self, configs):
        self.static_variables = resolve_static_channels(configs)
        self.out_slice = slice(*configs.label_idx)
        super().__init__(configs)

    def get_model(self):
        cfg = self.configs
        role = "LaDCast DCAE"
        project, source, path, signature = read_source(cfg, cfg.ladcast_codec_project, role, match_sequence=False)
        if source["load_model"].lower() != "ladcast" or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("LaDCast diffusion requires a LaDCast Stage1 DCAE project")
        codec = FrozenStage(project, SphericalCodec)
        verify_source(project, path, signature, role)
        if codec.model.static_variables != self.static_variables:
            raise ValueError("LaDCast DCAE source must use the same static variables")
        self.codec_signature = signature
        return LatentEDM(codec, cfg)

    def on_train_start(self):
        super().on_train_start()
        if not self.model.auto_latent_norm or bool(self.model.stats_fitted.item()):
            return
        dataset = self.trainer.train_dataloader.dataset
        limit = int(getattr(self.configs, "ladcast_calibration_windows", 256))
        if limit < 0:
            raise ValueError("ladcast_calibration_windows must be nonnegative (0 = all training windows)")
        count = min(limit or len(dataset), len(dataset))
        indices = torch.linspace(0, len(dataset) - 1, steps=count, dtype=torch.float64).round().long().tolist()
        histories = (dataset[i][0].unsqueeze(0).to(self.device) for i in indices)
        self.model.fit_latent_stats(histories)

    def configure_optimizers(self):
        cfg = self.configs
        params = (p for p in self.model.denoiser.parameters() if p.requires_grad)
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
        raise ValueError(f"Unsupported LaDCast Stage2 scheduler: {scheduler_type!r}")

    def on_before_optimizer_step(self, optimizer):
        super().on_before_optimizer_step(optimizer)
        limit = float(getattr(self.configs, "ladcast_grad_clip_norm", 1.0))
        if limit > 0:
            torch.nn.utils.clip_grad_norm_(self.model.denoiser.parameters(), limit)

    def training_step(self, batch, batch_idx):
        x, y, metadata = self.unpack_batch(batch)
        loss = self.model.training_loss(x, y, timestamps=metadata.get("timestamps"))
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, metadata = self.unpack_batch(batch)
        cfg = self.configs
        generator = torch.Generator(device=x.device).manual_seed(cfg.seed + batch_idx)
        timestamps = metadata.get("timestamps")
        loss = self.model.training_loss(x, y, generator=generator, timestamps=timestamps)
        output = self.sample_ensemble(
            x,
            frames=y.shape[1],
            members=cfg.ladcast_validation_members,
            steps=cfg.ladcast_validation_steps,
            generator=generator,
            timestamps=timestamps,
        ).mean(dim=1)
        return {
            "val_loss": loss.detach(),
            "batch_size": x.shape[0],
            "output": output.detach(),
            "label": y[:, :, self.out_slice].detach(),
        }

    def sample_ensemble(
        self, x, *, frames=None, members=None, steps=None, generator=None, timestamps=None, sampler=None
    ):
        cfg = self.configs
        return self.model.sample_ensemble(
            x,
            self.test_seq if frames is None else frames,
            cfg.ladcast_members if members is None else members,
            cfg.ladcast_steps if steps is None else steps,
            generator,
            timestamps=timestamps,
            sampler=sampler,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        super().on_save_checkpoint(checkpoint)
        checkpoint["ladcast_codec_signature"] = self.codec_signature
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        super().on_load_checkpoint(checkpoint)
        if checkpoint.get("ladcast_codec_signature") != self.codec_signature:
            raise ValueError("LaDCast checkpoint requires its original Stage1 DCAE project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )


Model = DiffusionStage
