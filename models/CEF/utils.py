"""Self-contained utility helpers for CEF."""

import math

import torch


WEATHERBENCH_STATIC_VARIABLES = ("orography", "lsm")


def latitude_weights(field):
    """Normalized cosine-latitude area weights matching WeatherBench cell centers."""
    rows = field.shape[-2]
    angles = (torch.arange(rows, device=field.device, dtype=torch.float32) + 0.5) * (math.pi / rows)
    weights = angles.sin()
    return (weights / weights.mean())[:, None]


def resolve_cef_runtime(cfg, pre_seq_length, aft_seq_length, label_idx):
    """Resolve effective CEF schedule and static variables at model init.

    When ``cfg.cef_adapt_to_dataset`` is False (strict mode), returns the exact
    hardcoded parameters from ``cfg`` untouched.
    When ``cfg.cef_adapt_to_dataset`` is True, deterministically adapts the
    WeatherBench frame interval (1h), history/direct/iter horizons, lead stride,
    and active static fields to match the loaded dataset configuration.
    """
    variant = str(cfg.cef_variant)
    frame_hours = int(cfg.cef_frame_hours)
    history_hours = int(cfg.cef_history_hours)
    direct_hours = int(cfg.cef_direct_hours)
    iter_hours = int(getattr(cfg, "cef_iter_hours", direct_hours))
    train_lead_stride = int(cfg.cef_train_lead_stride)
    static_variables = list(cfg.cef_static_variables)
    adapted = False

    if bool(getattr(cfg, "cef_adapt_to_dataset", False)):
        dataset_name = str(getattr(cfg, "dataset", "") or "").lower()
        if dataset_name and dataset_name != "weatherbench":
            raise ValueError(
                f"CEF cef_adapt_to_dataset 仅支持 WeatherBench 全球格点数据，当前 dataset={cfg.dataset!r}。"
            )
        in_cats = list(cfg.in_category)
        lo, hi = int(label_idx[0]), int(label_idx[1])
        outside = [in_cats[i] for i in range(len(in_cats)) if not (lo <= i < hi)]

        known_static = set(static_variables) | set(WEATHERBENCH_STATIC_VARIABLES)
        new_static = [name for name in outside if name in known_static]
        if new_static != static_variables:
            static_variables = new_static
            adapted = True

        # Multi-STL WeatherBench caches consecutive 1-hour frames.
        if dataset_name == "weatherbench" and frame_hours != 1:
            frame_hours = 1
            adapted = True

        if pre_seq_length < 2:
            raise ValueError(f"CEF requires pre_seq_length >= 2, got {pre_seq_length}")

        max_history_hours = (pre_seq_length - 1) * frame_hours
        new_history_hours = min(history_hours, max_history_hours)
        new_history_hours = max(frame_hours, (new_history_hours // frame_hours) * frame_hours)
        if new_history_hours != history_hours:
            history_hours = new_history_hours
            adapted = True

        if variant == "continuous":
            new_direct_hours = aft_seq_length * frame_hours
            if new_direct_hours != direct_hours:
                direct_hours = new_direct_hours
                adapted = True
            new_iter_hours = min(iter_hours, direct_hours)
            new_iter_hours = max(frame_hours, (new_iter_hours // frame_hours) * frame_hours)
            if new_iter_hours != iter_hours:
                iter_hours = new_iter_hours
                adapted = True
        else:
            if direct_hours != frame_hours:
                direct_hours = frame_hours
                adapted = True
            if iter_hours != frame_hours:
                iter_hours = frame_hours
                adapted = True

        new_stride = max(1, min(train_lead_stride, aft_seq_length))
        if new_stride != train_lead_stride:
            train_lead_stride = new_stride
            adapted = True

    return {
        "frame_hours": frame_hours,
        "history_hours": history_hours,
        "direct_hours": direct_hours,
        "iter_hours": iter_hours,
        "train_lead_stride": train_lead_stride,
        "static_variables": static_variables,
        "adapted": adapted,
    }


def resolve_channel_order(in_category, out_category, label_idx, static_variables):
    """Validate CEF channel layout and return channel permutation [dynamic..., static...] or None."""
    in_cats = list(in_category)
    dynamic = list(out_category)
    static = list(static_variables)
    lo, hi = int(label_idx[0]), int(label_idx[1])

    if not dynamic or lo < 0 or hi > len(in_cats) or hi - lo != len(dynamic) or in_cats[lo:hi] != dynamic:
        raise ValueError(
            f"CEF out_category {dynamic!r} must match in_category[{lo}:{hi}] ({in_cats[lo:hi]!r})"
        )
    if len(set(static)) != len(static):
        raise ValueError(f"Duplicate variables in cef_static_variables: {static!r}")

    dynamic_indices = list(range(lo, hi))
    dynamic_set = set(dynamic_indices)
    static_indices = []
    for name in static:
        matches = [i for i, cat in enumerate(in_cats) if cat == name and i not in dynamic_set]
        if not matches:
            raise ValueError(
                f"CEF static variable {name!r} not found outside label_idx in in_category {in_cats!r}"
            )
        static_indices.append(matches[0])

    used = dynamic_set | set(static_indices)
    if len(used) != len(in_cats):
        extra = [in_cats[i] for i in range(len(in_cats)) if i not in used]
        raise ValueError(
            f"CEF requires in_category to contain only out_category and cef_static_variables; unexpected: {extra!r}"
        )

    order = dynamic_indices + static_indices
    channel_order = None if order == list(range(len(in_cats))) else tuple(order)
    return len(dynamic), len(static_indices), channel_order


def validate_residual_std(residual_std, expected_shape):
    """Validate optional per-hour per-variable residual standard deviations."""
    if residual_std is None:
        return None
    tensor = torch.as_tensor(residual_std, dtype=torch.float32)
    if tuple(tensor.shape) != tuple(expected_shape) or not torch.all(torch.isfinite(tensor) & (tensor > 0)):
        raise ValueError(f"cef_residual_std must contain positive finite values with shape {expected_shape}")
    return tensor


@torch.no_grad()
def estimate_residual_std(
    dataloader,
    *,
    unpack_batch,
    prepare_history,
    extract_targets,
    channels,
    frame_hours,
    direct_frames,
    max_batches=64,
    eps=1e-6,
):
    """Estimate standardized per-lead per-variable residual std from training batches.

    Follows origin/Continuous-Ensemble-Forecasting/create_dataset.py:
        std(target[:, lead] - history[:, -1]) over (batch, H, W).
    """
    if max_batches < 1:
        raise ValueError(f"cef_residual_std_max_batches must be >= 1, got {max_batches}")

    sum_diff = None
    sum_sq = None
    count = 0
    seen_batches = 0

    for raw_batch in dataloader:
        # Handle Lightning CombinedLoader tuples (batch, batch_idx, dataloader_idx)
        if (
            isinstance(raw_batch, tuple)
            and len(raw_batch) == 3
            and isinstance(raw_batch[1], int)
            and isinstance(raw_batch[2], int)
        ):
            raw_batch = raw_batch[0]

        x, y, _ = unpack_batch(raw_batch)
        history = prepare_history(x)
        current = history[:, -1:, :channels].to(dtype=torch.float64)
        target = extract_targets(y).to(dtype=torch.float64)
        diff = target - current  # [B, T_aft, C, H, W]

        batch_sum = diff.sum(dim=(0, 3, 4)).cpu()
        batch_sq = diff.square().sum(dim=(0, 3, 4)).cpu()
        if sum_diff is None:
            sum_diff = batch_sum
            sum_sq = batch_sq
        else:
            sum_diff += batch_sum
            sum_sq += batch_sq

        count += int(diff.shape[0] * diff.shape[3] * diff.shape[4])
        seen_batches += 1
        if seen_batches >= max_batches:
            break

    if sum_diff is None or count <= 0:
        return None

    mean = sum_diff / float(count)
    var = (sum_sq / float(count) - mean.square()).clamp_min(0.0)
    std = var.sqrt().clamp_min(float(eps)).to(dtype=torch.float32)

    table = torch.ones((direct_frames * frame_hours, channels), dtype=torch.float32)
    for lead in range(std.shape[0]):
        hour_idx = (lead + 1) * frame_hours - 1
        if hour_idx < table.shape[0]:
            table[hour_idx] = std[lead]
    return table
