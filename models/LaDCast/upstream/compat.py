"""Compatibility with the diffusers version in the Multi-STL environment."""

from dataclasses import dataclass

import torch
from torch import nn
from diffusers.utils import BaseOutput

try:
    from diffusers.models.autoencoders.vae import EncoderOutput
except ImportError:
    @dataclass
    class EncoderOutput(BaseOutput):
        latent: torch.Tensor

from ...diffusers_compat import RMSNorm

try:
    from diffusers.models.normalization import get_normalization
except ImportError:
    def get_normalization(norm_type, num_features):
        if norm_type == "batch_norm":
            return nn.BatchNorm2d(num_features)
        if norm_type == "rms_norm":
            return RMSNorm(num_features, eps=1e-5)
        if norm_type == "layer_norm":
            return nn.LayerNorm(num_features)
        raise ValueError(f"Unsupported LaDCast normalization: {norm_type}")


class LinearSiLU(nn.Module):
    def __init__(self, width, hidden):
        super().__init__()
        self.proj = nn.Linear(width, hidden)

    def forward(self, inputs):
        return torch.nn.functional.silu(self.proj(inputs))


class SiluFeedForward(nn.Module):
    """Linear-SiLU, dropout and output projection with the release's state keys."""

    def __init__(self, width, mult, dropout):
        super().__init__()
        hidden = int(width * mult)
        self.net = nn.Sequential(LinearSiLU(width, hidden), nn.Dropout(dropout), nn.Linear(hidden, width))

    def forward(self, inputs):
        return self.net(inputs)


def get_1d_rotary_pos_embed(dim, pos, theta, *, use_real):
    """Compute the real rotary pair on the position tensor's device."""
    if not use_real or dim % 2:
        raise ValueError("LaDCast requires real rotary embeddings of even dimension")
    scales = theta ** (-torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / dim)
    angles = torch.outer(pos.float(), scales)
    return angles.cos().repeat_interleave(2, dim=-1), angles.sin().repeat_interleave(2, dim=-1)
