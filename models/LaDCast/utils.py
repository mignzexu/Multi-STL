"""模型目录内自包含工具模块。"""


from argparse import Namespace
import hashlib
import json
from inspect import signature
import math
from pathlib import Path


import torch
from torch import nn
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm


def latitude_weights(field):
    rows = field.shape[-2]
    angles = (torch.arange(rows, device=field.device, dtype=torch.float32) + 0.5) * (math.pi / rows)
    weights = angles.sin()
    return (weights / weights.mean())[:, None]


def ensemble_crps(ensemble, target, *, area_weighted=True):
    """Empirical CRPS in target units, reduced over the grid but not time or variable."""
    if ensemble.ndim != 6 or ensemble.shape[:1] + ensemble.shape[2:] != target.shape or ensemble.shape[1] == 0:
        raise ValueError("Expected ensemble [B,M,T,C,H,W] and matching target [B,T,C,H,W]")
    deviations = ensemble.float() - target.float()[:, None]
    members = ensemble.shape[1]
    observed_distance = deviations.abs().mean(dim=1)
    sorted_members = deviations.sort(dim=1).values
    weights = (2 * torch.arange(members, device=ensemble.device) + 1 - members).reshape(1, -1, 1, 1, 1, 1)
    pair_distance = (weights * sorted_members).sum(dim=1) / members**2
    score = observed_distance - pair_distance
    if area_weighted:
        score = score * latitude_weights(target)
    return score.mean(dim=(-2, -1))


@torch.no_grad()
def rollout_ensemble(x, sample_block, *, history_frames, block_frames, frames, members, steps, generator):
    """Roll each ensemble member forward using its own forecast history."""
    if min(frames, members) < 1:
        raise ValueError("Ensemble sampling requires positive forecast frames and members")
    forecasts = []
    for _ in range(members):
        history = x
        parts = []
        for offset in range(0, frames, block_frames):
            block = sample_block(history, steps, generator)
            parts.append(block[:, :frames - offset])
            history = torch.cat((history, block), dim=1)[:, -history_frames:].contiguous()
        forecasts.append(torch.cat(parts, dim=1))
    return torch.stack(forecasts, dim=1)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_source(configs, name, role, *, match_sequence):
    if not isinstance(name, str) or not name.strip() or name in (".", "..") or "/" in name or "\\" in name:
        raise ValueError(f"{role} must name a source project under work_dirs")
    root = Path(configs.work_dirs).resolve()
    project = (root / name).resolve()
    if project.parent != root:
        raise ValueError(f"{role} project resolves outside work_dirs")
    metadata = project / "obj_config.json"
    raw = metadata.read_bytes()
    source = json.loads(raw)
    fields = ["in_category", "out_category", "img_size", "std_method", "std_params"]
    if match_sequence:
        fields.append("total_seq")
    for field in fields:
        if source[field] != getattr(configs, field):
            raise ValueError(f"{role} source and current stage disagree on {field}")
    matches = sorted(path for path in (project / "model").glob("epoch*.ckpt") if path.is_file())
    if len(matches) != 1:
        raise ValueError(f"{role} source must contain exactly one best epoch checkpoint")
    checkpoint = matches[0]
    signature = {"config": hashlib.sha256(raw).hexdigest(), "checkpoint": _sha256(checkpoint)}
    return project, source, checkpoint, signature


def verify_source(project, checkpoint, signature, role):
    if (_sha256(checkpoint) != signature["checkpoint"]
            or _sha256(project / "obj_config.json") != signature["config"]):
        raise RuntimeError(f"{role} project changed while being loaded")


class FrozenStage(nn.Module):
    """独立只读来源模块加载器：按来源配置重建纯网络、严格恢复唯一 epoch 权重并锁定冻结/eval。"""

    def __init__(self, obj_dir, network):
        super().__init__()
        self.obj_dir = Path(obj_dir)
        with (self.obj_dir / "obj_config.json").open(encoding="utf-8") as handle:
            self.obj_configs = Namespace(**json.load(handle))
        self.model = network(self.obj_configs)
        ckpt_dir = self.obj_dir / "model"
        ckpts = sorted(p for p in ckpt_dir.glob("epoch*.ckpt") if p.is_file())
        if len(ckpts) != 1:
            raise RuntimeError(f"无法唯一确定 epoch checkpoint: {ckpts}")
        checkpoint = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        state_dict = {
            k[len("model."):]: v
            for k, v in checkpoint["state_dict"].items()
            if k.startswith("model.")
        }
        self.model.load_state_dict(state_dict, strict=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    def forward(self, x):
        return self.model(x)


if "bias" in signature(DiffusersRMSNorm).parameters:
    RMSNorm = DiffusersRMSNorm
else:

    class RMSNorm(DiffusersRMSNorm):
        def __init__(self, dim, eps, elementwise_affine=True, bias=False):
            super().__init__(dim, eps, elementwise_affine)
            self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

        def forward(self, hidden_states):
            output = super().forward(hidden_states)
            return output if self.bias is None else output + self.bias
