"""Multi-STL stages for SSLDM-ISI reconstruction and latent forecasting."""

from functools import partial

import torch
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

from models.ensemble import rollout_ensemble

from ..Model_system import System
from ..stage_sources import FrozenStage, read_source, verify_source
from .config import ALIASES, stage_name
from .SSLDM_ISI_model import IntensityCodec, LatentForecast


class SSLDMStage(System):
    def __init__(self, configs):
        if list(configs.in_category) != ["tp"] or list(configs.out_category) != ["tp"] or list(configs.label_idx) != [0, 1]:
            raise ValueError("SSLDM-ISI WeatherBench mode expects only tp in inputs and labels")
        if configs.std_method != "z_score":
            raise ValueError("SSLDM-ISI WeatherBench mode expects z-score precipitation standardization")
        super().__init__(configs)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        return optimizer


class CodecStage(SSLDMStage):
    def get_model(self):
        return IntensityCodec(self.configs)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.model(batch_x)

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss, _ = self.model.reconstruction_loss(torch.cat((x, y), dim=1), stochastic=True)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        _, y, _ = self.unpack_batch(batch)
        loss, output = self.model.reconstruction_loss(y, stochastic=False)
        return {"val_loss": loss.detach(), "batch_size": y.shape[0], "output": output, "label": y}

    def test_step(self, batch, batch_idx):
        _, target, _ = self.unpack_batch(batch)
        return super().test_step((target, target), batch_idx)


class DiffusionStage(SSLDMStage):
    source_prefix = "model.codec."

    def __init__(self, configs):
        super().__init__(configs)
        decay = getattr(configs, "ssldm_ema_decay", None)
        self.ema_denoiser = None
        self.ema_updates = 0
        if decay is not None:
            self.ema_every = int(configs.ssldm_ema_every)
            if not 0 <= decay < 1 or self.ema_every < 1:
                raise ValueError("SSLDM-ISI EMA requires 0 <= decay < 1 and a positive update interval")
            self.ema_denoiser = AveragedModel(
                self.model.denoiser, multi_avg_fn=get_ema_multi_avg_fn(decay),
            ).eval().requires_grad_(False)

    def configure_optimizers(self):
        cfg = self.configs
        optimizer_name = getattr(cfg, "ssldm_optimizer", "adamw")
        if optimizer_name == "adamw":
            optimizer = super().configure_optimizers()
        elif optimizer_name == "adam":
            params = (p for p in self.model.denoiser.parameters() if p.requires_grad)
            optimizer = torch.optim.Adam(params, lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
            self._last_configured_optimizer = optimizer
        else:
            raise ValueError(f"Unsupported SSLDM-ISI optimizer: {optimizer_name}")
        if self.ema_denoiser is not None:
            from lightning.pytorch.strategies import DeepSpeedStrategy, FSDPStrategy

            if self._trainer is not None and isinstance(self.trainer.strategy, (DeepSpeedStrategy, FSDPStrategy)):
                raise ValueError("SSLDM-ISI EMA currently requires unsharded parameters")
            optimizer.register_step_post_hook(self._update_ema)
        return optimizer

    def _update_ema(self, optimizer, args, kwargs):
        self.ema_updates += 1
        if self.ema_updates == 1 or self.ema_updates % self.ema_every == 0:
            self.ema_denoiser.update_parameters(self.model.denoiser)

    def get_model(self):
        cfg = self.configs
        role = "SSLDM-ISI codec"
        project, source, path, signature = read_source(cfg, cfg.ssldm_codec_project, role, match_sequence=False)
        if source["load_model"].lower() not in ALIASES or stage_name(source["train_stage"]) != "Stage1":
            raise ValueError("SSLDM-ISI diffusion requires an SSLDM-ISI Stage1 codec project")
        codec = FrozenStage(project, IntensityCodec)
        verify_source(project, path, signature, role)
        self.codec_signature = signature
        return LatentForecast(codec, cfg)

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
            x, frames=y.shape[1], members=cfg.ssldm_validation_members,
            steps=cfg.ssldm_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y}

    @torch.no_grad()
    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        sample_block = self.model.sample_block
        if self.ema_denoiser is not None and self.ema_updates > 0:
            sample_block = partial(sample_block, denoiser=self.ema_denoiser.module.eval())
        return rollout_ensemble(
            x, sample_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.ssldm_members if members is None else members,
            steps=cfg.ssldm_steps if steps is None else steps, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["ssldm_codec_signature"] = self.codec_signature
        if self.ema_denoiser is not None:
            checkpoint["ssldm_ema_updates"] = self.ema_updates
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items() if not key.startswith(self.source_prefix)
        }

    def on_load_checkpoint(self, checkpoint):
        self.ema_updates = checkpoint.get("ssldm_ema_updates", 0)
        if checkpoint.get("ssldm_codec_signature") != self.codec_signature:
            raise ValueError("SSLDM-ISI checkpoint requires its original Stage1 codec project")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefix)
        )
