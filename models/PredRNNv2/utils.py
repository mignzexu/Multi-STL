import math

import numpy as np
import torch

from timm.optim import create_optimizer_v2
from timm.scheduler import (
    CosineLRScheduler, MultiStepLRScheduler, StepLRScheduler, TanhLRScheduler,
)
from torch.optim.lr_scheduler import OneCycleLR


def _optimizer(model, cfg):
    name = getattr(cfg, "optimizer", "adam").lower()
    params = model.parameters()
    decay = getattr(cfg, "weight_decay", 0.0)
    if getattr(cfg, "filter_bias_and_bn", False):
        skip = getattr(model, "no_weight_decay", lambda: ())()
        groups = {}
        for key, p in model.named_parameters():
            if not p.requires_grad:
                continue
            exempt = p.ndim == 1 or key.endswith(".bias") or key in skip
            groups.setdefault(exempt, []).append(p)
        params = [
            dict(params=values, weight_decay=0.0 if exempt else decay, lr_scale=1.0)
            for exempt, values in groups.items()
        ]
        decay = 0.0
    options = {}
    if getattr(cfg, "opt_eps", None) is not None:
        options["eps"] = cfg.opt_eps
    if getattr(cfg, "opt_betas", None) is not None:
        options["betas"] = tuple(cfg.opt_betas)
    try:
        return create_optimizer_v2(
            params, opt=name, lr=cfg.learning_rate, weight_decay=decay,
            momentum=getattr(cfg, "momentum", 0.9), filter_bias_and_bn=False, **options,
        )
    except AssertionError as exc:
        raise ValueError(f"Invalid optimizer {name!r}: {exc}") from exc


def configure_training(module):
    cfg = module.configs
    opt = _optimizer(module.model, cfg)
    module._last_configured_optimizer = opt
    name = str(getattr(cfg, "scheduler", "onecycle")).lower()
    if name == "none":
        return {"optimizer": opt}

    warmup = dict(
        warmup_t=getattr(cfg, "warmup_epoch", getattr(cfg, "warmup_t", 0)),
        warmup_lr_init=getattr(cfg, "warmup_lr_init", 1e-5),
    )
    if name == "onecycle":
        # One process even with LayerParallel. Lightning already accounts for accumulation.
        scheduler = OneCycleLR(
            opt, max_lr=cfg.learning_rate, total_steps=module.trainer.estimated_stepping_batches,
            final_div_factor=getattr(cfg, "final_div_factor", 1e4),
        )
    elif name in ("cosine", "tanh"):
        options = dict(t_initial=cfg.epoch, lr_min=getattr(cfg, "lr_min", 1e-6), **warmup)
        if name == "cosine":
            scheduler = CosineLRScheduler(opt, k_decay=getattr(cfg, "k_decay", 1.0), **options)
        else:
            scheduler = TanhLRScheduler(opt, **options)
    elif name in ("step", "multistep"):
        decay = getattr(cfg, "decay_epoch", 100)
        rate = getattr(cfg, "decay_rate", 0.1)
        if name == "step":
            scheduler = StepLRScheduler(opt, decay_t=decay, decay_rate=rate, **warmup)
        else:
            milestones = sorted(decay) if isinstance(decay, (list, tuple)) else [decay]
            scheduler = MultiStepLRScheduler(opt, decay_t=milestones, decay_rate=rate, **warmup)
    else:
        raise ValueError(f"Unknown scheduler {name!r}")
    interval = "step" if name == "onecycle" else "epoch"
    return {"optimizer": opt, "lr_scheduler": {"scheduler": scheduler, "interval": interval}}


def sampling_mask(x, cfg, step, eta):
    """One Bernoulli draw per sequence and frame, broadcast over space and channels."""
    pre, aft = cfg.total_seq
    batch = x.shape[0]
    if getattr(cfg, "reverse_scheduled_sampling", 0):
        start, end = cfg.r_sampling_step_1, cfg.r_sampling_step_2
        if step < start:
            history_prob, eta = 0.5, 0.5
        elif step < end:
            history_prob = 1.0 - 0.5 * math.exp(-(step - start) / cfg.r_exp_alpha)
            eta = 0.5 - (0.5 / (end - start)) * (step - start)
        else:
            history_prob, eta = 1.0, 0.0
        history = np.random.random_sample((batch, pre - 1)) < history_prob
        future = np.random.random_sample((batch, aft - 1)) < eta
        mask = np.concatenate((history, future), axis=1)
    elif cfg.scheduled_sampling:
        eta = max(0.0, eta - cfg.sampling_changing_rate) if step < cfg.sampling_stop_iter else 0.0
        mask = np.random.random_sample((batch, aft - 1)) < eta
    else:
        return 0.0, x.new_zeros((batch, aft - 1, 1, 1, 1))
    return eta, torch.as_tensor(mask, dtype=x.dtype, device=x.device)[:, :, None, None, None]


def reshape_patch(img_tensor, patch_size):
    assert 5 == img_tensor.ndim
    batch_size, seq_length, img_height, img_width, num_channels = img_tensor.shape
    a = img_tensor.reshape(batch_size, seq_length,
                                img_height//patch_size, patch_size,
                                img_width//patch_size, patch_size,
                                num_channels)
    b = a.transpose(3, 4)
    patch_tensor = b.reshape(batch_size, seq_length,
                                  img_height//patch_size,
                                  img_width//patch_size,
                                  patch_size*patch_size*num_channels)
    return patch_tensor


def reshape_patch_back(patch_tensor, patch_size):
    batch_size, seq_length, patch_height, patch_width, channels = patch_tensor.shape
    img_channels = channels // (patch_size*patch_size)
    a = patch_tensor.reshape(batch_size, seq_length,
                                  patch_height, patch_width,
                                  patch_size, patch_size,
                                  img_channels)
    b = a.transpose(3, 4)
    img_tensor = b.reshape(batch_size, seq_length,
                                patch_height * patch_size,
                                patch_width * patch_size,
                                img_channels)
    return img_tensor
