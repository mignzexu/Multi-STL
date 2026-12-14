"""Input and checkpoint contract for official CEF forecasts."""

import json

import numpy as np
import torch

from .CEF_model import CEFNet


OFFICIAL_VARIABLES = ("z500", "t850", "t2m", "u10", "v10")


def official_batches(args, device, generator):
    options = json.loads(args.official.with_name("config.json").read_text(encoding="utf-8"))
    model = CEFNet(
        channels=len(OFFICIAL_VARIABLES), static_channels=2, img_size=(32, 64),
        filters=options["filters"], frame_hours=options["delta_t"],
        history_hours=-options["conditioning_times"][1], direct_hours=options["t_max"],
        variant=options["model"],
    )
    if options["conditioning_times"][0] != 0:
        raise ValueError("The official CEF history must include the analysis at hour zero")
    model.load_state_dict(torch.load(args.official, map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    stats = json.loads(args.norm_factors.read_text(encoding="utf-8"))
    mean = torch.tensor([stats[name]["mean"] for name in OFFICIAL_VARIABLES], device=device, dtype=torch.float32)[None, None, :, None, None]
    std = torch.tensor([stats[name]["std"] for name in OFFICIAL_VARIABLES], device=device, dtype=torch.float32)[None, None, :, None, None]
    if not torch.all(torch.isfinite(mean) & torch.isfinite(std) & (std > 0)):
        raise ValueError("Official normalization statistics must be finite with positive deviations")

    with np.load(args.input, allow_pickle=False) as archive:
        history, target = archive["history"], archive["target"]
    if history.ndim != 5 or target.ndim != 5 or history.shape[0] != target.shape[0]:
        raise ValueError("NPZ requires aligned five-dimensional history and target arrays")
    for offset in range(0, len(history), args.batch_size):
        x = torch.as_tensor(history[offset:offset + args.batch_size], device=device, dtype=torch.float32)
        y = torch.as_tensor(target[offset:offset + args.batch_size], device=device, dtype=torch.float32)
        channels = len(OFFICIAL_VARIABLES)
        x = torch.cat(((x[:, :, :channels] - mean) / std, x[:, :, channels:]), dim=2)
        ensemble = model.sample(x, frames=y.shape[1], members=args.members or (1 if model.variant == "deterministic" else 10),
                                steps=args.steps or 20, generator=generator)
        yield ensemble * std + mean, y, OFFICIAL_VARIABLES, model.frame_hours, True
