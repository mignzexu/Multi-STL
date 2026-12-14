"""Tensor operations for independent ensemble evaluation."""

import math

import torch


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
