"""Self-contained utilities for TianXing-S2S (latitude-weighted RMSE, frozen stage loader, RMSNorm shim)."""

from argparse import Namespace
import hashlib
from inspect import signature
import json
from pathlib import Path

from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
import torch
from torch import nn


def latitude_weights(field):
    """Upstream TianXing-S2S latitude cosine weights on linspace(-90, 90, H)."""
    rows = field.shape[-2]
    latitudes = torch.linspace(-90.0, 90.0, rows, device=field.device, dtype=torch.float32)
    weights = torch.cos(torch.deg2rad(latitudes))
    return (weights / weights.mean()).view(1, 1, rows, 1)


def compute_weighted_rmse(pred, target):
    """Upstream TianXing-S2S latitude-weighted RMSE loss."""
    error = pred.float() - target.float()
    weights = latitude_weights(error)
    mse_weighted = (error * error) * weights
    return torch.sqrt(mse_weighted.mean().clamp_min(1e-12))


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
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
    signature_info = {"config": hashlib.sha256(raw).hexdigest(), "checkpoint": _sha256(checkpoint)}
    return project, source, checkpoint, signature_info


def verify_source(project, checkpoint, signature_info, role):
    if (
        _sha256(checkpoint) != signature_info["checkpoint"]
        or _sha256(project / "obj_config.json") != signature_info["config"]
    ):
        raise RuntimeError(f"{role} project changed while being loaded")


class FrozenStage(nn.Module):
    """Read-only frozen loader for a pre-trained pure network saved in a Multi-STL project."""

    def __init__(self, obj_dir, network):
        super().__init__()
        self.obj_dir = Path(obj_dir)
        with (self.obj_dir / "obj_config.json").open(encoding="utf-8") as handle:
            self.obj_configs = Namespace(**json.load(handle))
        self.model = network(self.obj_configs)
        ckpt_dir = self.obj_dir / "model"
        ckpts = sorted(p for p in ckpt_dir.glob("epoch*.ckpt") if p.is_file())
        if len(ckpts) != 1:
            raise RuntimeError(f"Expected exactly one epoch*.ckpt under {ckpt_dir}, found {ckpts}")
        checkpoint = torch.load(ckpts[0], map_location="cpu", weights_only=False)
        state_dict = {
            key[len("model."):]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        if not state_dict:
            raise RuntimeError(f"Checkpoint {ckpts[0]} contains no 'model.*' parameters")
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
