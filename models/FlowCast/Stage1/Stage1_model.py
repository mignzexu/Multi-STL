"""FlowCast (b-rbmp/FlowCast): frame KL autoencoder and PatchGAN."""

import torch
from diffusers.models import AutoencoderKL
from torch import nn
from torch.func import functional_call
from torch.nn import functional as F


class FrameCodec(nn.Module):
    """Apply the same spatial autoencoder to each frame, preserving leading axes."""

    def __init__(self, cfg):
        super().__init__()
        widths = tuple(cfg.flowcast_vae_widths)
        groups = cfg.flowcast_vae_groups
        self.latent_channels = cfg.flowcast_latent_channels
        self.chunk_size = cfg.flowcast_codec_batch
        if not widths or groups < 1 or any(w < groups or w % groups for w in widths):
            raise ValueError("FlowCast VAE widths must be positive multiples of its group count")
        if min(self.chunk_size, self.latent_channels, cfg.flowcast_vae_layers) < 1:
            raise ValueError("FlowCast VAE frame batch, latent channels and layer count must be positive")
        self.factor = 2 ** (len(widths) - 1)
        if any(size < self.factor or size % self.factor for size in cfg.img_size):
            raise ValueError(f"Both WeatherBench grid dimensions must be divisible by {self.factor}")
        channels = len(cfg.out_category)
        self.vae = AutoencoderKL(
            in_channels=channels, out_channels=channels, latent_channels=self.latent_channels,
            block_out_channels=widths, layers_per_block=cfg.flowcast_vae_layers,
            norm_num_groups=groups, down_block_types=("DownEncoderBlock2D",) * len(widths),
            up_block_types=("UpDecoderBlock2D",) * len(widths),
        )

    def encode(self, frames):
        chunks = frames.reshape(-1, *frames.shape[-3:]).split(self.chunk_size)
        latent = torch.cat([self.vae.encode(chunk).latent_dist.mode() for chunk in chunks])
        if latent.device != frames.device:
            latent = latent.to(frames.device, non_blocking=True)
        return latent.reshape(*frames.shape[:-3], *latent.shape[-3:])

    def decode(self, latent):
        chunks = latent.reshape(-1, *latent.shape[-3:]).split(self.chunk_size)
        pixels = torch.cat([self.vae.decode(chunk).sample for chunk in chunks])
        if pixels.device != latent.device:
            pixels = pixels.to(latent.device, non_blocking=True)
        return pixels.reshape(*latent.shape[:-3], *pixels.shape[-3:])

    def reconstruct(self, frames):
        decoded, divergences = [], []
        for chunk in frames.reshape(-1, *frames.shape[-3:]).split(self.chunk_size):
            posterior = self.vae.encode(chunk).latent_dist
            sample = self.vae.decode(posterior.mode()).sample
            if sample.device != frames.device:
                sample = sample.to(frames.device, non_blocking=True)
            decoded.append(sample)
            mean, logvar = posterior.mean.float(), posterior.logvar.float()
            kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar)
            kl_sum = kl.flatten(1).sum(dim=1)
            if kl_sum.device != frames.device:
                kl_sum = kl_sum.to(frames.device, non_blocking=True)
            divergences.append(kl_sum)
        return torch.cat(decoded).reshape_as(frames), torch.cat(divergences).mean()

    def forward(self, frames):
        return self.decode(self.encode(frames))


class PatchDiscriminator(nn.Sequential):
    """FlowCast's BatchNorm PatchGAN and adaptive hinge objective (no RGB loss)."""

    def __init__(self, channels):
        layers = [nn.Conv2d(channels, 64, 4, 2, 1), nn.LeakyReLU(0.2)]
        width = 64
        for stride in (2, 2, 1):
            layers.extend([nn.Conv2d(width, 2 * width, 4, stride, 1, bias=False),
                           nn.BatchNorm2d(2 * width), nn.LeakyReLU(0.2)])
            width *= 2
        layers.append(nn.Conv2d(width, 1, 4, 1, 1))
        super().__init__(*layers)
        for layer in layers:
            if isinstance(layer, nn.Conv2d):
                nn.init.normal_(layer.weight, 0.0, 0.02)
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.normal_(layer.weight, 1.0, 0.02)

    def adversarial_loss(self, real, prediction, nll, decoder_weight, weight, active):
        # Separate the two parameter gradients while using Lightning's normal
        # optimizer/accumulation path. Both upstream AdamW optimizers have the same LR.
        hinge = 0.5 * (F.relu(1 - self(real.detach())).mean()
                       + F.relu(1 + self(prediction.detach())).mean())
        if not active:
            return 0.0 * hinge
        frozen = {name: param.detach() for name, param in self.named_parameters()}
        generator_loss = -functional_call(self, frozen, (prediction,)).mean()
        nll_grad = torch.autograd.grad(nll, decoder_weight, retain_graph=True)[0]
        adv_grad = torch.autograd.grad(generator_loss, decoder_weight, retain_graph=True)[0]
        ratio = nll_grad.float().norm() / (adv_grad.float().norm() + 1e-4)
        return hinge + weight * ratio.detach().clamp(max=1e4) * generator_loss
