"""Self-contained utilities for LaDCast (dataset channel resolution, LpLoss, PowerEMA, Karras noise, frozen loader)."""

from argparse import Namespace
import hashlib
from inspect import signature
import json
import math
from pathlib import Path

from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm
import torch
from torch import nn

KNOWN_STATIC_VARIABLES = frozenset({
    "orography",
    "lsm",
    "slt",
    "terrain",
    "dem",
    "land_sea_mask",
    "soil_type",
    "standard_deviation_of_orography",
    "angle_of_sub_gridscale_orography",
    "anisotropy_of_sub_gridscale_orography",
    "slope_of_sub_gridscale_orography",
})


def resolve_static_channels(configs):
    """Validate dataset channel contract and infer static channel count from dataset config."""
    inputs = list(configs.in_category)
    outputs = list(configs.out_category)
    start, end = configs.label_idx
    if not outputs or not 0 <= start < end <= len(inputs) or inputs[start:end] != outputs:
        raise ValueError("LaDCast requires label_idx to select out_category from in_category in order")
    if min(configs.total_seq) < 1:
        raise ValueError("LaDCast requires positive history and forecast sequence lengths")

    aux_vars = inputs[:start] + inputs[end:]
    configured = getattr(configs, "ladcast_static_variables", None)
    if configured is None:
        static_vars = [name for name in aux_vars if str(name).lower() in KNOWN_STATIC_VARIABLES]
    else:
        configured_set = {str(name).lower() for name in configured}
        static_vars = [name for name in aux_vars if str(name).lower() in configured_set]
    return static_vars


def latitude_weights(field):
    """Cosine-of-latitude area weights normalized to unit mean, shape [H, 1]."""
    rows = field.shape[-2]
    angles = (torch.arange(rows, device=field.device, dtype=torch.float32) + 0.5) * (math.pi / rows)
    weights = angles.sin()
    return (weights / weights.mean())[:, None]


def relative_l2_loss(pred, target, *, lat_weighted=True, eps=1e-8):
    """Upstream LaDCast LpLoss(d=2, p=2, reduce_dims=[0, 1], reductions='mean') with zero-field guard."""
    pred_f = pred.float()
    target_f = target.float()
    if lat_weighted:
        w = latitude_weights(target_f)
        diff = torch.norm((w * (pred_f - target_f)).flatten(start_dim=-2), p=2, dim=-1)
        ynorm = torch.norm((w * target_f).flatten(start_dim=-2), p=2, dim=-1)
    else:
        diff = torch.norm((pred_f - target_f).flatten(start_dim=-2), p=2, dim=-1)
        ynorm = torch.norm(target_f.flatten(start_dim=-2), p=2, dim=-1)
    rel = torch.where(ynorm > eps, diff / ynorm.clamp_min(eps), diff)
    return rel.mean()


def compute_ema_decay(optimization_step, *, max_decay=0.9999, inv_gamma=1.0, power=0.66667, update_after_step=1000):
    """Exact diffusers.training_utils.EMAModel.get_decay(use_ema_warmup=True) formula."""
    step = max(0, int(optimization_step) - int(update_after_step) - 1)
    if step <= 0:
        return 0.0
    decay = 1.0 - (1.0 + step / float(inv_gamma)) ** (-float(power))
    return min(max(decay, 0.0), float(max_decay))


@torch.no_grad()
def step_ema(source_module, ema_module, ema_step_buffer, *, max_decay, inv_gamma, power, update_after_step):
    """Advance EMA step counter and blend source_module parameters into ema_module (cross-device safe)."""
    ema_step_buffer.add_(1)
    decay = compute_ema_decay(
        int(ema_step_buffer.item()),
        max_decay=max_decay,
        inv_gamma=inv_gamma,
        power=power,
        update_after_step=update_after_step,
    )
    one_minus_decay = 1.0 - decay
    for averaged, current in zip(ema_module.parameters(), source_module.parameters()):
        src = current if current.device == averaged.device else current.to(averaged.device, non_blocking=True)
        if decay == 0.0:
            averaged.copy_(src)
        else:
            averaged.lerp_(src, one_minus_decay)
    return decay


def sample_karras_sigma_indices(sigmas, batch_size, *, p_mean=-1.2, p_std=1.2, generator=None, device="cpu"):
    """Upstream Karras_sigmas_lognormal nearest-sigma index sampler on scheduler.sigmas[:-1]."""
    rnd_normal = torch.randn((batch_size, 1), device=device, generator=generator)
    sigma = (rnd_normal * p_std + p_mean).exp()
    grid = sigmas[:-1].to(device=device, dtype=sigma.dtype).view(1, -1)
    return torch.argmin(torch.abs(grid - sigma), dim=1)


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
            block = sample_block(history, steps, generator, offset)
            parts.append(block[:, :frames - offset])
            history = torch.cat((history, block), dim=1)[:, -history_frames:].contiguous()
        forecasts.append(torch.cat(parts, dim=1))
    return torch.stack(forecasts, dim=1)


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
