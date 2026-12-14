"""Intensity-structure codec and separable latent denoiser for WeatherBench tp."""

import math
from argparse import Namespace

import torch
from torch import nn
from torch.nn import functional as F

from ..CasCast.CasCast_model import DiffusionTime, FrameCodec


class IntensityCodec(FrameCodec):
    def __init__(self, configs):
        super().__init__(Namespace(
            cascast_vae_widths=configs.ssldm_vae_widths,
            cascast_vae_groups=configs.ssldm_vae_groups,
            cascast_vae_layers=configs.ssldm_vae_layers,
            cascast_latent_channels=configs.ssldm_latent_channels,
            out_category=configs.out_category,
            img_size=configs.img_size,
        ))
        thresholds = torch.tensor(configs.ssldm_rain_thresholds, dtype=torch.float32)
        if not thresholds.numel() or not (torch.isfinite(thresholds) & (thresholds > 0)).all():
            raise ValueError("SSLDM-ISI requires finite positive rain thresholds in meters")
        weights = (configs.ssldm_kl_weight, configs.ssldm_intensity_weight, configs.ssldm_structure_weight)
        if any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("SSLDM-ISI VAE loss weights must be finite and nonnegative")
        metric = configs.std_params["metric"]
        mean = torch.as_tensor(metric["mean"]).item()
        std = torch.as_tensor(metric["std"]).item()
        if not math.isfinite(std) or std <= 0:
            raise ValueError("SSLDM-ISI requires a positive precipitation normalization scale")
        self.register_buffer("thresholds", ((thresholds - mean) / std).view(1, 1, -1, 1, 1))
        self.register_buffer("transition", (0.2 * thresholds / std).view(1, 1, -1, 1, 1))
        self.kl_weight, self.intensity_weight, self.structure_weight = weights

    def reconstruction_loss(self, frames, *, stochastic):
        prediction, kl = self.reconstruct(frames, stochastic=stochastic)
        error = prediction.float() - frames.float()
        predicted_rain = ((prediction.float() - self.thresholds) / self.transition).sigmoid()
        observed_rain = ((frames.float() - self.thresholds) / self.transition).sigmoid()
        intensity = F.l1_loss(predicted_rain, observed_rain)
        structure = 0.5 * (error.diff(dim=-1).abs().mean() + error.diff(dim=-2).abs().mean())
        loss = error.abs().mean() + self.kl_weight * kl.float()
        return loss + self.intensity_weight * intensity + self.structure_weight * structure, prediction


def temporal_shift(frames):
    """Shift a quarter of the channels in each direction, with zero boundaries."""
    quarter = frames.shape[2] // 4
    previous, following, current = frames.split((quarter, quarter, frames.shape[2] - 2 * quarter), dim=2)
    previous = torch.cat((torch.zeros_like(previous[:, :1]), previous[:, :-1]), dim=1)
    following = torch.cat((following[:, 1:], torch.zeros_like(following[:, :1])), dim=1)
    return torch.cat((previous, following, current), dim=2)


def per_frame(layer, frames):
    return layer(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])


class AxisAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, tokens):
        normalized = self.norm(tokens)
        output, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return tokens + output


class SpacetimeConversion(nn.Module):
    """Temporal-shift residual block followed by spatial, temporal, spatial attention."""

    def __init__(self, width, heads, time_width):
        super().__init__()
        self.first = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.second = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, width, 3, padding=1))
        self.time = nn.Linear(time_width, width)
        self.spatial_in = AxisAttention(width, heads)
        self.temporal = AxisAttention(width, heads)
        self.spatial_out = AxisAttention(width, heads)

    def forward(self, x, time):
        b, t, c, h, w = x.shape
        hidden = per_frame(self.first, temporal_shift(x))
        hidden = hidden + self.time(time)[:, None, :, None, None]
        hidden = x + temporal_shift(per_frame(self.second, hidden))
        spatial = hidden.permute(0, 1, 3, 4, 2).reshape(b * t, h * w, c)
        spatial = self.spatial_in(spatial).reshape(b, t, h * w, c)
        temporal = spatial.transpose(1, 2).reshape(b * h * w, t, c)
        temporal = self.temporal(temporal).reshape(b, h * w, t, c)
        spatial = temporal.transpose(1, 2).reshape(b * t, h * w, c)
        return self.spatial_out(spatial).reshape(b, t, h, w, c).permute(0, 1, 4, 2, 3)


class SeparableUNet(nn.Module):
    def __init__(self, channels, history, forecast, factor, width, heads, levels):
        super().__init__()
        if heads < 1 or width < 4 or width % 4 or width % heads or levels < 1:
            raise ValueError("SSLDM-ISI needs positive heads and levels, with width divisible by heads and four")
        self.time = DiffusionTime(width)
        self.forecast_position = nn.Parameter(torch.empty(1, forecast, width, 1, 1))
        nn.init.normal_(self.forecast_position, std=0.02)

        condition_layers = [nn.Conv2d(1, width, 3, padding=1), nn.SiLU()]
        for _ in range(int(math.log2(factor))):
            condition_layers.extend((nn.Conv2d(width, width, 4, stride=2, padding=1), nn.SiLU()))
        condition_layers.append(nn.Conv2d(width, 1, 3, padding=1))
        self.pixel_condition = nn.Sequential(*condition_layers)
        self.condition_projection = nn.Conv2d(history * (channels + 1), width, 1)
        self.input_projection = nn.Conv2d(channels, width, 3, padding=1)

        self.down = nn.ModuleList()
        self.up = nn.ModuleList()
        for level in range(levels):
            dim = width * 2 ** level
            self.down.append(nn.ModuleList((
                SpacetimeConversion(dim, heads, width),
                nn.Conv2d(dim, 2 * dim, 4, stride=2, padding=1),
            )))
        self.bottom = SpacetimeConversion(width * 2 ** levels, heads, width)
        for level in reversed(range(levels)):
            dim = width * 2 ** level
            self.up.append(nn.ModuleList((
                nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(2 * dim, dim, 3, padding=1)),
                nn.Conv2d(2 * dim, dim, 1),
                SpacetimeConversion(dim, heads, width),
            )))
        self.output = nn.Sequential(nn.GroupNorm(4, width), nn.SiLU(), nn.Conv2d(width, channels, 3, padding=1))

    def condition(self, pixels, latent):
        resized = F.interpolate(pixels.flatten(0, 1), size=latent.shape[-2:], mode="bilinear", align_corners=False)
        spatial = resized.unflatten(0, pixels.shape[:2]) + per_frame(self.pixel_condition, pixels)
        return self.condition_projection(torch.cat((spatial, latent), dim=2).flatten(1, 2))

    def forward(self, noisy, time, condition):
        x = per_frame(self.input_projection, noisy) + condition[:, None] + self.forecast_position
        embedding = self.time(time)
        skips = []
        for block, downsample in self.down:
            x = block(x, embedding)
            skips.append(x)
            x = per_frame(downsample, x)
        x = self.bottom(x, embedding)
        for upsample, merge, block in self.up:
            x = per_frame(upsample, x)
            x = per_frame(merge, torch.cat((x, skips.pop()), dim=2))
            x = block(x, embedding)
        return per_frame(self.output, x)


class LatentForecast(nn.Module):
    def __init__(self, codec, configs):
        super().__init__()
        self.codec = codec
        self.forecast = configs.total_seq[1]
        self.scale = configs.ssldm_latent_scale
        self.timesteps = configs.ssldm_timesteps
        factor = codec.model.factor
        levels = configs.ssldm_levels
        if levels < 1 or any(size % (factor * 2 ** levels) for size in configs.img_size):
            raise ValueError("SSLDM-ISI grid must be divisible by codec and U-Net downsampling factors")
        if self.timesteps < 2 or not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("SSLDM-ISI requires at least two diffusion steps and a positive latent scale")
        self.denoiser = SeparableUNet(
            codec.model.latent_channels, *configs.total_seq, factor,
            configs.ssldm_width, configs.ssldm_heads, levels,
        )
        self.register_buffer("alphas", (1 - torch.linspace(1e-4, 0.02, self.timesteps)).cumprod(0))

    def _condition(self, history, denoiser):
        with torch.no_grad():
            latent = self.codec.model.encode(history).float() * self.scale
        return denoiser.condition(history, latent)

    def training_loss(self, history, frames, generator=None):
        condition = self._condition(history, self.denoiser)
        with torch.no_grad():
            target = self.codec.model.encode(frames).float() * self.scale
        time = torch.randint(self.timesteps, (target.shape[0],), device=target.device, generator=generator)
        alpha = self.alphas[time].view(-1, 1, 1, 1, 1)
        noise = torch.randn(target.shape, device=target.device, generator=generator)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        velocity = alpha.sqrt() * noise - (1 - alpha).sqrt() * target
        return F.mse_loss(self.denoiser(noisy, time, condition), velocity)

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None, *, denoiser=None):
        if not 1 <= steps <= self.timesteps:
            raise ValueError("SSLDM-ISI sampling steps must be within the trained diffusion schedule")
        denoiser = self.denoiser if denoiser is None else denoiser
        condition = self._condition(history, denoiser)
        shape = (history.shape[0], self.forecast, self.codec.model.latent_channels, *condition.shape[-2:])
        latent = torch.randn(shape, device=history.device, generator=generator)
        indices = torch.linspace(self.timesteps - 1, 0, steps).round().int().tolist()
        for index, following in zip(indices, indices[1:] + [-1]):
            time = torch.full((shape[0],), index, device=latent.device, dtype=torch.long)
            velocity = denoiser(latent, time, condition)
            alpha = self.alphas[index]
            clean = alpha.sqrt() * latent - (1 - alpha).sqrt() * velocity
            if following < 0:
                return self.codec.model.decode(clean / self.scale)
            noise = (1 - alpha).sqrt() * latent + alpha.sqrt() * velocity
            next_alpha = self.alphas[following]
            latent = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise


if __name__ == "__main__":
    from .config import SSLDM_ISI_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    codec_options = SSLDM_ISI_Config(None, "Stage1").model_config
    codec_options.update(img_size=[16, 16], out_category=["tp"], ssldm_vae_widths=[8, 8, 8],
                         ssldm_vae_groups=4, ssldm_vae_layers=1, ssldm_latent_channels=2,
                         std_params={"metric": {"mean": [0.0], "std": [1.0]}})
    codec = nn.ModuleDict({"model": IntensityCodec(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = SSLDM_ISI_Config(None, "Stage2").model_config
    options.update(img_size=[16, 16], total_seq=[2, 2], ssldm_width=8, ssldm_heads=2,
                   ssldm_levels=1, ssldm_timesteps=8)
    model = LatentForecast(codec, Namespace(**options)).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"SSLDM-ISI VAE and spacetime forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
