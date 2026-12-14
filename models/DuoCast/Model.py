"""Multi-STL low-band and high-band DuoCast training stages."""

from argparse import Namespace

import torch

from models.ensemble import rollout_ensemble

from ..Model_system import System
from ..stage_sources import load_frozen_stage, read_source, verify_source
from .config import stage_name
from .DuoCast_model import MicroDynamic, PrecipFlow


class DuoCastStage(System):
    def __init__(self, configs):
        if list(configs.in_category) != ["tp"] or list(configs.out_category) != ["tp"] or list(configs.label_idx) != [0, 1]:
            raise ValueError("DuoCast WeatherBench mode expects only tp in both inputs and labels")
        if configs.std_method != "z_score":
            raise ValueError("DuoCast WeatherBench mode expects z-score precipitation standardization")
        super().__init__(configs)

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            return {"optimizer": optimizer, "lr_scheduler": self.step_lr(optimizer, warmup_steps=1000, constant=True)}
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
            x, frames=y.shape[1], members=cfg.duocast_validation_members,
            steps=cfg.duocast_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": output, "label": y}

    @torch.no_grad()
    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        cfg = self.configs
        return rollout_ensemble(
            x, self.model.sample_block, history_frames=self.pre_seq_length, block_frames=self.aft_seq_length,
            frames=self.test_seq if frames is None else frames,
            members=cfg.duocast_members if members is None else members,
            steps=cfg.duocast_steps if steps is None else steps, generator=generator,
        )

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        checkpoint["duocast_source_signatures"] = self.source_signatures
        checkpoint["state_dict"] = {
            key: value for key, value in checkpoint["state_dict"].items()
            if not key.startswith(self.source_prefixes)
        }

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("duocast_source_signatures") != self.source_signatures:
            raise ValueError("DuoCast checkpoint requires its original source projects")
        checkpoint["state_dict"].update(
            (key, value) for key, value in self.state_dict().items() if key.startswith(self.source_prefixes)
        )


class LowStage(DuoCastStage):
    source_prefixes = ("model.backbone.",)

    def get_model(self):
        cfg = self.configs
        if cfg.duocast_fragment_frames < 1 or self.aft_seq_length % cfg.duocast_fragment_frames:
            raise ValueError("DuoCast forecast length must be a multiple of the fragment length")
        if any(size < 8 or size % 8 for size in cfg.img_size):
            raise ValueError("DuoCast grid height and width must be divisible by eight")
        backbone, signature = load_frozen_stage(cfg, cfg.duocast_backbone_project, "backbone", "DuoCast")
        self.source_signatures = {"backbone": signature}
        return PrecipFlow(backbone, cfg)


class HighStage(DuoCastStage):
    def get_model(self):
        cfg = self.configs
        role = "DuoCast low-band"
        project, source, path, signature = read_source(
            cfg, cfg.duocast_low_project, role, match_sequence=True,
        )
        if source["load_model"].lower() != "duocast" or stage_name(source["train_stage"]) != "Stage2":
            raise ValueError("DuoCast high-band training requires a DuoCast Stage2 project")
        # Stage2 checkpoints omit their frozen Stage1. Rebuild that dependency
        # and use Stage2's checkpoint hook before loading its trained parameters.
        source["work_dirs"] = cfg.work_dirs
        low = LowStage(Namespace(**source))
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        low.on_load_checkpoint(checkpoint)
        low.load_state_dict(checkpoint["state_dict"], strict=True)
        verify_source(project, path, signature, role)

        codec, codec_signature = load_frozen_stage(cfg, cfg.duocast_codec_project, "codec", "DuoCast")
        self.source_signatures = {"low": signature, "codec": codec_signature, **low.source_signatures}
        low_prefix = "model.low.backbone." if cfg.duocast_joint_low else "model.low."
        self.source_prefixes = ("model.codec.", low_prefix)
        return MicroDynamic(low.model, codec, cfg)
