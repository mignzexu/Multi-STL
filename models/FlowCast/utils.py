"""Self-contained utilities for FlowCast (data validation, LR schedule, test order, frozen stage loader)."""

from argparse import Namespace
import hashlib
from itertools import islice
import json
from pathlib import Path

import torch
from torch import nn


def validate_data_config(configs):
    start, end = configs.label_idx
    inputs, outputs = list(configs.in_category), list(configs.out_category)
    if not 0 <= start < end <= len(inputs) or inputs[start:end] != outputs:
        raise ValueError("FlowCast requires label_idx to select out_category from in_category in order")
    if min(*configs.total_seq, configs.test_seq) < 1:
        raise ValueError("FlowCast history and forecast windows must be nonempty")


def target_fields(frames, configs):
    if frames.shape[2] == len(configs.out_category):
        return frames
    if frames.shape[2] != len(configs.in_category):
        raise ValueError("FlowCast target must have all input variables or only the configured output variables")
    start, end = configs.label_idx
    return frames[:, :, start:end]


def build_step_lr(stage, optimizer):
    configs = stage.configs
    steps = stage.optimizer_steps()
    warmup = round(steps * configs.flowcast_lr_warmup)
    minimum = configs.flowcast_min_lr_ratio
    return stage.step_lr(optimizer, warmup_steps=warmup, start_factor=0.1, min_factor=minimum)


class TestSampleOrder:
    """Track dataset indices in the active single-process test sampler order."""

    def __init__(self, sampler, save_interval=None):
        if save_interval is not None and save_interval < 1:
            raise ValueError("FlowCast save_interval must be positive")
        self.size = len(sampler)
        self.indices = tuple(islice(sampler, self.size)) if save_interval is not None else ()
        self.save_interval = save_interval
        self.seen = 0

    def next_batch(self, batch_size):
        start = self.seen
        self.seen = min(start + batch_size, self.size)
        # Match System.test_sample: save at most one eligible sample per batch.
        saved = next(
            (
                (offset, index)
                for offset, index in enumerate(self.indices[start:self.seen])
                if index % self.save_interval == 0
            ),
            None,
        )
        return self.seen - start, saved


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FrozenStage(nn.Module):
    """Read-only frozen loader for a pre-trained pure network saved in a Multi-STL project."""

    def __init__(self, obj_dir, network):
        super().__init__()
        self.obj_dir = Path(obj_dir)
        self.obj_configs = self._load_object_config()
        self.model = network(self.obj_configs)
        self._load_model_weights()
        self.requires_grad_(False)
        self.eval()

    def _load_object_config(self):
        config_path = self.obj_dir / "obj_config.json"
        with config_path.open(encoding="utf-8") as handle:
            return Namespace(**json.load(handle))

    def _load_model_weights(self):
        checkpoint_dir = self.obj_dir / "model"
        checkpoint_files = sorted(
            path
            for path in checkpoint_dir.glob("epoch*.ckpt")
            if path.is_file()
        )
        if not checkpoint_files:
            raise FileNotFoundError(f"No epoch*.ckpt found under {checkpoint_dir}")
        if len(checkpoint_files) != 1:
            raise RuntimeError(f"Expected exactly one epoch*.ckpt under {checkpoint_dir}, found {checkpoint_files}")
        checkpoint = torch.load(checkpoint_files[0], map_location="cpu", weights_only=False)
        state_dict = {
            key[len("model."):]: value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("model.")
        }
        if not state_dict:
            raise RuntimeError(f"Checkpoint {checkpoint_files[0]} contains no 'model.*' parameters")
        self.model.load_state_dict(state_dict, strict=True)

    def train(self, mode=True):
        return super().train(False)

    def forward(self, *args, **kwargs):
        return self.model(*args, **kwargs)
