"""Multi-STL adapter for the deterministic backbone and DiffCast residual model."""

import hashlib
import json
from pathlib import Path

import torch

from ..Model_system import System
from ..test2.Model_Loader import ModelLoader
from .DiffCast_model import DiffCastNet


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SourceBackbone(ModelLoader):
    def forward(self, x):
        return self.model(x)


class Model(System):
    def get_model(self):
        cfg = self.configs
        if list(cfg.in_category) != list(cfg.out_category) or list(cfg.label_idx) != [0, len(cfg.out_category)]:
            raise ValueError("DiffCast requires matching input/output variables in the same order")
        if cfg.diffcast_fragment_frames < 1 or self.aft_seq_length % cfg.diffcast_fragment_frames:
            raise ValueError("The DiffCast forecast length must be a multiple of the fragment length")
        if any(size < 8 or size % 8 for size in cfg.img_size):
            raise ValueError("The DiffCast grid height and width must be divisible by eight")
        name = cfg.diffcast_source_project
        if not name or name in (".", "..") or "/" in name or "\\" in name:
            raise ValueError("diffcast_source_project must be a project name within work_dirs")
        root = Path(cfg.work_dirs).resolve()
        project = (root / name).resolve()
        if project.parent != root:
            raise ValueError("DiffCast backbone project resolves outside work_dirs")
        source_cfg = json.loads((project / "obj_config.json").read_text(encoding="utf-8"))
        alias = source_cfg["load_model"].lower()
        if alias == "gsta":
            from ..SimVP_gSTA.gSTA_model import gSTA_Model
            network = gSTA_Model
        elif alias == "simvp_incepu":
            from ..SimVP_IncepU.IncepU_model import IncepU_Model

            def network(options):
                return IncepU_Model(vars(options))
        else:
            raise ValueError(f"DiffCast backbone {alias!r} must be gsta or simvp_incepu")
        for field in ("in_category", "out_category", "total_seq", "img_size", "std_method", "std_params"):
            if source_cfg[field] != getattr(cfg, field):
                raise ValueError(f"DiffCast backbone and target project disagree on {field}")
        files = sorted((project / "model").glob("epoch*.ckpt"))
        if len(files) != 1:
            raise ValueError("DiffCast requires exactly one backbone epoch checkpoint")
        self.backbone_sha256 = _sha256(files[0])
        source = SourceBackbone(project, network)
        if _sha256(files[0]) != self.backbone_sha256:
            raise RuntimeError("DiffCast backbone checkpoint changed while loading")
        # The active Trainer owns placement. Do not reuse source hardware settings.
        source.obj_configs.gpu_count = 0
        source.obj_configs.devices = 1
        backbone = source if cfg.diffcast_freeze_backbone else source.model.requires_grad_(True)
        return DiffCastNet(
            backbone, len(cfg.out_category), cfg.diffcast_fragment_frames, cfg.diffcast_filters,
            cfg.diffcast_timesteps, cfg.diffcast_loss_alpha, cfg.diffcast_objective,
        )

    def configure_optimizers(self):
        params = (parameter for parameter in self.model.parameters() if parameter.requires_grad)
        optimizer = torch.optim.AdamW(params, lr=self.configs.learning_rate, weight_decay=self.configs.weight_decay)
        self._last_configured_optimizer = optimizer
        if getattr(self.configs, "published_lr", False):
            return {"optimizer": optimizer, "lr_scheduler": self.step_lr(optimizer, warmup_steps=1000)}
        return optimizer

    def training_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        loss = self.model.training_loss(x, y)
        return {"loss": loss, "train_loss": loss.detach(), "batch_size": x.shape[0]}

    def validation_step(self, batch, batch_idx):
        x, y, _ = self.unpack_batch(batch)
        world_size = self._trainer.world_size if self._trainer is not None else 1
        seed = self.configs.seed + world_size * batch_idx + self.global_rank
        generator = torch.Generator(device=x.device).manual_seed(seed)
        loss = self.model.training_loss(x, y, generator)
        forecast = self.sample_ensemble(
            x, frames=y.shape[1], members=self.configs.diffcast_validation_members,
            steps=self.configs.diffcast_validation_steps, generator=generator,
        ).mean(dim=1)
        return {"val_loss": loss.detach(), "batch_size": x.shape[0], "output": forecast, "label": y}

    @torch.no_grad()
    def sample_ensemble(self, x, *, frames=None, members=None, steps=None, generator=None):
        frames = self.test_seq if frames is None else frames
        members = self.configs.diffcast_members if members is None else members
        steps = self.configs.diffcast_steps if steps is None else steps
        if min(frames, members) < 1:
            raise ValueError("DiffCast requires positive frames and members")
        output = []
        for _ in range(members):
            history = x
            pieces = []
            for offset in range(0, frames, self.aft_seq_length):
                block = self.model.sample_block(history, steps, generator)
                pieces.append(block[:, :frames - offset])
                history = torch.cat((history, block), dim=1)[:, -self.pre_seq_length:].contiguous()
            output.append(torch.cat(pieces, dim=1))
        return torch.stack(output, dim=1)

    def forward(self, batch_x, batch_y=None, **kwargs):
        return self.sample_ensemble(batch_x, **kwargs).mean(dim=1)

    def on_save_checkpoint(self, checkpoint):
        if self.configs.diffcast_freeze_backbone:
            checkpoint["diffcast_backbone_sha256"] = self.backbone_sha256
            checkpoint["state_dict"] = {
                key: value for key, value in checkpoint["state_dict"].items()
                if not key.startswith("model.backbone.")
            }

    def on_load_checkpoint(self, checkpoint):
        if self.configs.diffcast_freeze_backbone:
            if checkpoint.get("diffcast_backbone_sha256") != self.backbone_sha256:
                raise ValueError("DiffCast checkpoint was trained with a different frozen backbone")
            checkpoint["state_dict"].update(
                (key, value) for key, value in self.state_dict().items()
                if key.startswith("model.backbone.")
            )
