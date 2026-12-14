"""Decode members from released CasCast weights and unscaled SEVIR coarse latents."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .CasCast_model import CasFormer, FrameCodec, LatentDiffusion


def load_released_state(path, name):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    state = saved["model"][name] if isinstance(saved.get("model"), dict) else saved
    converted = {}
    for key, value in state.items():
        key = key.removeprefix("module.")
        if name == "autoencoder_kl":
            # The release used the pre-processor API names for mid-block VAE attention.
            # Current diffusers uses the same tensors under projection names.
            old_names = {"query": "to_q", "key": "to_k", "value": "to_v", "proj_attn": "to_out.0"}
            parts = key.split(".")
            if "attentions" in parts and len(parts) > 2 and parts[-2] in old_names:
                parts[-2] = old_names[parts[-2]]
                key = ".".join(parts)
        if key in converted:
            raise ValueError(f"Duplicate checkpoint key after CasCast conversion: {key}")
        converted[key] = value
    return converted


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diffusion", required=True, type=Path)
    parser.add_argument("--autoencoder", required=True, type=Path)
    parser.add_argument("--input", required=True, type=Path, help="NPZ with coarse_latents [B,12,4,48,48]")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--latent-scale", required=True, type=float)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--members", type=int, default=4)
    parser.add_argument("--guidance", type=float, default=1.0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0 < args.latent_scale < float("inf") or args.members < 1 or not 1 <= args.steps <= 1000:
        parser.error("Use a finite positive latent scale, at least one member and steps in [1,1000]")
    if args.output.exists():
        parser.error("Output path already exists")

    device = torch.device(args.device)
    denoiser = CasFormer(
        grid=(48, 48), channels=4, frames=12, patch=2,
        frame_width=256, sequence_width=1152, frame_heads=4, sequence_heads=16,
        frame_depth=12, sequence_depth=12,
    )
    denoiser.load_state_dict(load_released_state(args.diffusion, "casformer"), strict=True)
    diffusion = LatentDiffusion(denoiser, 1000, 0.1, args.guidance).to(device).eval()
    config = SimpleNamespace(
        cascast_vae_widths=[128, 256, 512, 512], cascast_vae_groups=32,
        cascast_vae_layers=2, cascast_latent_channels=4, out_category=["vil"], img_size=[384, 384],
    )
    codec = FrameCodec(config)
    codec.load_state_dict(load_released_state(args.autoencoder, "autoencoder_kl"), strict=True)
    codec.to(device).eval()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    with np.load(args.input, allow_pickle=False) as archive:
        coarse = torch.from_numpy(archive["coarse_latents"]).float()
    if coarse.ndim != 5 or coarse.shape[0] < 1 or tuple(coarse.shape[1:]) != (12, 4, 48, 48):
        raise ValueError("CasCast release expects coarse_latents [B,12,4,48,48]")

    cases = []
    for case in coarse.split(1):
        condition = case.to(device) * args.latent_scale
        members = []
        for _ in range(args.members):
            latent = diffusion.sample(condition, args.steps, generator=generator)
            members.append(codec.decode(latent / args.latent_scale).cpu())
        cases.append(torch.stack(members, dim=1))
    with args.output.open("xb") as stream:
        np.savez_compressed(stream, members=torch.cat(cases, dim=0).numpy())


if __name__ == "__main__":
    main()
