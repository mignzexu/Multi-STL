"""Streaming WeatherBench verification of FlowCast's decoded ensemble."""

from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch.nn import functional as F

from .ensemble import ensemble_crps


def _contingency(events):
    forecast, observed = events.unbind(0)
    axes = (0, 2, 3)  # preserve lead time in [B,T,H,W]
    return torch.stack(((forecast & observed).sum(axes), forecast.sum(axes), observed.sum(axes)), dim=-1)


def _fraction_sums(events, scale):
    fractions = events.float()
    if scale > 1:
        before, after = scale // 2, (scale - 1) // 2
        flat = fractions.flatten(0, 2).unsqueeze(1)
        # Separable zero-padded moving average, including the edges and even scales.
        flat = F.avg_pool2d(F.pad(flat, (before, after, 0, 0)), (1, scale), stride=1)
        flat = F.avg_pool2d(F.pad(flat, (0, 0, before, after)), (scale, 1), stride=1)
        fractions = flat.reshape_as(fractions)
    forecast, observed = fractions.unbind(0)
    error = (forecast - observed).square().sum((0, 2, 3), dtype=torch.float64)
    reference = fractions.square().sum((0, 1, 3, 4), dtype=torch.float64)
    return torch.stack((error, reference), dim=-1)


def _csi(counts):
    hits, forecast, observed = counts.unbind(-1)
    return hits / (forecast + observed - hits).clamp_min(1)


def _fss(sums):
    error, reference = sums.unbind(-1)
    # The score is undefined when neither field has any events.
    score = torch.where(reference > 0, 1 - error / reference, torch.nan)
    values, valid = score.tolist(), (reference > 0).tolist()
    return [[value if present else None for value, present in zip(row, mask)]
            for row, mask in zip(values, valid)]


class EnsembleVerification:
    def __init__(self, configs, device):
        self.categories = tuple(configs.out_category)
        self.thresholds = tuple(tuple(values) if "cvm" in configs.metrics else ()
                                for values in configs.threshold)
        self.steps = configs.test_seq
        self.members = configs.flowcast_members
        self.grid = tuple(configs.img_size)
        self.pool_size = min(16, *self.grid)
        self.scales = tuple(scale for scale in (1, 4, 16) if scale <= min(self.grid))

        def zeros(*shape):
            return torch.zeros(shape, device=device, dtype=torch.float64)

        self.samples = zeros()
        self.crps = zeros(self.steps, len(self.categories))
        self.mse = zeros(self.steps, len(self.categories))
        self.counts = [zeros(self.steps, len(values), 2, 3) for values in self.thresholds]
        self.fractions = [zeros(self.steps, len(values), len(self.scales), 2) for values in self.thresholds]

    def update(self, ensemble, mean, observed):
        field_shape = (observed.shape[0], self.steps, len(self.categories), *self.grid)
        if (observed.shape != field_shape or mean.shape != field_shape
                or ensemble.shape != (observed.shape[0], self.members, *field_shape[1:])):
            raise ValueError("FlowCast test expects matching [B,T,C,H,W] fields and [B,M,T,C,H,W] members")
        self.samples += observed.shape[0]
        self.crps += ensemble_crps(ensemble, observed).clamp_min(0).sum(dim=0, dtype=torch.float64)
        self.mse += (mean - observed).square().sum((0, 3, 4), dtype=torch.float64)
        if not any(self.thresholds):
            return
        fields = torch.stack((mean, observed))
        flat = F.max_pool2d(fields.flatten(0, 2), self.pool_size, stride=self.pool_size, ceil_mode=True)
        pooled = flat.reshape(*fields.shape[:-2], *flat.shape[-2:])
        for channel, thresholds in enumerate(self.thresholds):
            for index, threshold in enumerate(thresholds):
                events = fields[:, :, :, channel] >= threshold
                self.counts[channel][:, index, 0] += _contingency(events)
                self.counts[channel][:, index, 1] += _contingency(pooled[:, :, :, channel] >= threshold)
                for size, scale in enumerate(self.scales):
                    self.fractions[channel][:, index, size] += _fraction_sums(events, scale)

    def result(self, reduce_sum=None):
        # Reduce sufficient statistics once; keep optional reduce_sum callable for compatibility.
        parts = [self.samples, self.crps, self.mse, *self.counts, *self.fractions]
        merged = torch.cat([part.flatten() for part in parts])
        if reduce_sum is not None:
            merged = reduce_sum(merged)
        if not torch.isfinite(merged).all():
            raise ValueError("FlowCast test predictions or targets produced non-finite scores")
        restored = [part.reshape(template.shape) for part, template in
                    zip(merged.cpu().split([part.numel() for part in parts]), parts)]
        samples, crps, mse, *events = restored
        n_samples = int(samples.item())
        if not n_samples:
            raise ValueError("FlowCast test did not evaluate any samples")
        n_pixels = n_samples * self.grid[0] * self.grid[1]
        crps = crps / n_samples
        mse = mse / n_pixels
        variables = {}
        for channel, name in enumerate(self.categories):
            scores = {
                "crps": crps[:, channel].mean().item(),
                "crps_by_lead": crps[:, channel].tolist(),
                "mse_by_lead": mse[:, channel].tolist(),
            }
            variables[name] = scores
            thresholds = self.thresholds[channel]
            if not thresholds:
                continue
            pixel, pooled = events[channel].unbind(dim=-2)
            hits, forecast, observed = pixel.unbind(-1)
            hss_numerator = 2 * (n_pixels * hits - forecast * observed)
            hss_denominator = n_pixels * (forecast + observed) - 2 * forecast * observed
            fractions = events[len(self.categories) + channel]
            scores.update(
                thresholds=list(thresholds),
                csi_by_lead=_csi(pixel).tolist(),
                pod_by_lead=(hits / observed.clamp_min(1)).tolist(),
                far_by_lead=((forecast - hits) / forecast.clamp_min(1)).tolist(),
                hss_by_lead=(hss_numerator / hss_denominator.clamp_min(1)).tolist(),
                csi_pooled=_csi(pooled.sum(dim=0)).tolist(),
                csi_pooled_by_lead=_csi(pooled).tolist(),
                fss_by_lead={str(scale): _fss(fractions[:, :, size])
                             for size, scale in enumerate(self.scales)},
            )
        return {
            "samples": n_samples,
            "members": self.members,
            "lead_steps": list(range(1, self.steps + 1)),
            "crps_method": "empirical_latitude_weighted",
            "csi_pool_size": self.pool_size,
            "variables": variables,
        }


def write_ensemble(path, frames, shape):
    """Write a float32 .npy from the spool without loading all samples into memory."""
    path = Path(path)
    frames.seek(0)
    with NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            np.lib.format.write_array_header_2_0(
                stream, {"shape": shape, "descr": np.dtype(np.float32).str, "fortran_order": False},
            )
            copyfileobj(frames, stream, length=1024 * 1024)
            stream.close()
            temporary.replace(path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)
