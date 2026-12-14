"""FlowCast adapters for the Multi-STL training and test interfaces."""

import math
from collections.abc import Mapping
from itertools import islice

import torch
from torch.utils.data.distributed import DistributedSampler

from ..Model_system import System


def unpack_batch(batch):
    if hasattr(System, "unpack_batch"):
        return System.unpack_batch(batch)
    if not isinstance(batch, (tuple, list)) or len(batch) not in (2, 3):
        raise ValueError("Expected (history, target) or (history, target, metadata)")
    history, target = batch[:2]
    metadata = batch[2] if len(batch) == 3 else {}
    for name, field in (("history", history), ("target", target)):
        if not isinstance(field, torch.Tensor) or field.ndim != 5:
            raise ValueError(f"{name} must be a [B,T,C,H,W] tensor")
    if history.shape[0] != target.shape[0] or not isinstance(metadata, Mapping):
        raise ValueError("History and target batch sizes must agree, and metadata must be a mapping")
    return history, target, metadata


def step_lr(stage, optimizer):
    configs = stage.configs
    estimate = getattr(stage, "optimizer_steps", None)
    steps = estimate() if estimate is not None else stage.trainer.estimated_stepping_batches
    if not math.isfinite(steps) or steps < 1:
        raise ValueError("FlowCast requires a finite, positive number of optimizer steps")
    steps = int(steps)
    warmup = round(steps * configs.flowcast_lr_warmup)
    minimum = configs.flowcast_min_lr_ratio
    if hasattr(stage, "step_lr"):
        return stage.step_lr(optimizer, warmup_steps=warmup, start_factor=0.1, min_factor=minimum)

    warmup = int(getattr(configs, "lr_warmup_steps", warmup))
    if warmup < 0 or not 0 <= minimum <= 1:
        raise ValueError("FlowCast warmup must be nonnegative and the minimum LR ratio must be in [0, 1]")

    def factor(step):
        if step < warmup:
            return 0.1 + 0.9 * step / warmup
        progress = min((step - warmup) / max(1, steps - warmup), 1.0)
        return minimum + 0.5 * (1 - minimum) * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    return {"scheduler": scheduler, "interval": "step", "frequency": 1}


class TestSampleOrder:
    """Track valid samples and their dataset indices in the actual test sampler order."""

    def __init__(self, sampler, save_interval=None):
        if save_interval is not None and save_interval < 1:
            raise ValueError("FlowCast save_interval must be positive")
        self.size = len(sampler)
        if isinstance(sampler, DistributedSampler):
            # DistributedSampler appends duplicates to the global tail before sharding.
            unique = len(range(sampler.rank, len(sampler.dataset), sampler.num_replicas))
            self.size = min(self.size, unique)
        self.indices = tuple(islice(sampler, self.size)) if save_interval is not None else ()
        self.save_interval = save_interval
        self.seen = 0

    def next_batch(self, batch_size):
        start = self.seen
        self.seen = min(start + batch_size, self.size)
        # Keep the framework's at-most-one saved sample per batch.
        saved = next(
            ((offset, index) for offset, index in enumerate(self.indices[start:self.seen])
             if index % self.save_interval == 0),
            None,
        )
        return self.seen - start, saved
