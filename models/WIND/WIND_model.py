"""Unconditional video diffusion and observation replacement on WeatherBench."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.ensemble import latitude_weights
from ..CasCast.CasCast_model import DiffusionTime, FeedForward


class VideoResidual(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.GroupNorm(4, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
            nn.GroupNorm(4, width), nn.SiLU(), nn.Conv3d(width, width, 3, padding=1),
        )

    def forward(self, video):
        return video + self.layers(video)


class RotaryVideoAttention(nn.Module):
    def __init__(self, width, heads, shape):
        super().__init__()
        self.heads = heads
        head_dim = width // heads
        if width % heads or head_dim % 6:
            raise ValueError("WIND bottleneck head width must be divisible by six for 3D RoPE")
        self.norm_attn = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        self.norm_mlp = nn.LayerNorm(width)
        self.mlp = FeedForward(width)
        axes = torch.meshgrid(*(torch.arange(n, dtype=torch.float32) for n in shape), indexing="ij")
        axis_dim = head_dim // 3
        scale = 10000 ** (-torch.arange(0, axis_dim, 2, dtype=torch.float32) / axis_dim)
        angles = torch.cat([axis.flatten()[:, None] * scale for axis in axes], dim=-1)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def _rotate(self, x):
        even, odd = x.float().unflatten(-1, (-1, 2)).unbind(-1)
        cos, sin = self.cos[:x.shape[-2]], self.sin[:x.shape[-2]]
        return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2).to(x.dtype)

    def forward(self, video):
        batch, width, frames, height, longitude = video.shape
        tokens = video.flatten(2).transpose(1, 2)
        q, k, v = self.qkv(self.norm_attn(tokens)).reshape(
            batch, tokens.shape[1], 3, self.heads, width // self.heads,
        ).permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(self._rotate(q), self._rotate(k), v)
        tokens = tokens + self.project(result.transpose(1, 2).reshape_as(tokens))
        tokens = tokens + self.mlp(self.norm_mlp(tokens))
        return tokens.transpose(1, 2).reshape(batch, width, frames, height, longitude)


class VideoUNet(nn.Module):
    def __init__(self, variables, static, configs):
        super().__init__()
        cfg = configs
        width, heads, depth = cfg.wind_width, cfg.wind_heads, cfg.wind_depth
        h, w = cfg.img_size
        self.window = sum(cfg.total_seq)
        if width < 4 or width % 4 or heads < 1 or depth < 1:
            raise ValueError("WIND requires width divisible by four and positive heads and depth")
        if h < 8 or w < 8 or h % 8 or w % 8:
            raise ValueError("WIND requires spatial dimensions divisible by eight")
        lat = (torch.arange(h, dtype=torch.float32) + 0.5) * (math.pi / h) - math.pi / 2
        lon = (torch.arange(w, dtype=torch.float32) + 0.5) * (2 * math.pi / w)
        lat, lon = torch.meshgrid(lat, lon, indexing="ij")
        self.register_buffer("coordinates", torch.stack((lat.sin(), lat.cos(), lon.sin(), lon.cos()))[None, :, None],
                             persistent=False)

        patch = (1, 2, 2)
        self.embedding = nn.Conv3d(variables + static + 4, width, patch, stride=patch)
        self.time = DiffusionTime(width) if cfg.wind_noise_condition else None
        self.first = VideoResidual(width)
        self.down1 = nn.Conv3d(width, 2 * width, patch, stride=patch)
        self.second = VideoResidual(2 * width)
        self.down2 = nn.Conv3d(2 * width, 4 * width, patch, stride=patch)
        self.middle = nn.Sequential(*(RotaryVideoAttention(
            4 * width, heads, (self.window, h // 8, w // 8),
        ) for _ in range(depth)))
        self.up2 = nn.ConvTranspose3d(4 * width, 2 * width, patch, stride=patch)
        self.third = VideoResidual(2 * width)
        self.up1 = nn.ConvTranspose3d(2 * width, width, patch, stride=patch)
        self.last = VideoResidual(width)
        self.recover = nn.ConvTranspose3d(width, variables, patch, stride=patch)

    def forward(self, video, time, static):
        fields = video.transpose(1, 2)
        batch, _, frames = fields.shape[:3]
        features = torch.cat((
            fields, static.transpose(1, 2).expand(-1, -1, frames, -1, -1),
            self.coordinates.expand(batch, -1, frames, -1, -1),
        ), dim=1)
        first = self.embedding(features)
        if self.time is not None:
            time_embedding = self.time(time.flatten() * 1000).unflatten(0, (batch, frames)).transpose(1, 2)
            first = first + time_embedding[..., None, None]
        first = self.first(first)
        second = self.second(self.down1(first))
        coarse = self.middle(self.down2(second))
        fine = self.third(self.up2(coarse) + second)
        return self.recover(self.last(self.up1(fine) + first)).transpose(1, 2)


class VideoPrior(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.variables = len(configs.out_category)
        self.history, self.forecast = configs.total_seq
        self.frame_hours = configs.data_stride
        static = len(configs.wind_static_variables)
        self.network = VideoUNet(self.variables, static, configs)

    def training_loss(self, x, y, generator=None):
        video = torch.cat((x[:, :, :self.variables], y[:, :, :self.variables]), dim=1).float()
        static = x[:, -1:, self.variables:]
        time = torch.rand(video.shape[:2], device=video.device, generator=generator)
        noise = torch.randn(video.shape, device=video.device, generator=generator)
        noisy = torch.lerp(video, noise, time[:, :, None, None, None])
        error = (self.network(noisy, time, static).float() - video).square()
        return (error * latitude_weights(video)).mean()

    @torch.no_grad()
    def sample_inpaint(self, observations, mask, static, steps, generator=None):
        if steps < 1 or mask.dtype != torch.bool or observations.shape[1] != self.network.window:
            raise ValueError("WIND expects a full training window, a Boolean observation mask and positive steps")
        mask = torch.broadcast_to(mask.to(observations.device), observations.shape)
        exact_frames = mask.flatten(2).all(dim=2)
        shape = observations.shape
        state = torch.randn(shape, device=observations.device, generator=generator)
        for index in range(steps, 0, -1):
            time = state.new_full(shape[:2], index / steps).masked_fill(exact_frames, 0)
            clean = self.network(torch.where(mask, observations, state), time, static).float()
            clean = torch.where(mask, observations, clean)
            state = torch.lerp(state, clean, 1 / index)
        return torch.where(mask, observations, state)

    def sample_block(self, x, steps, generator=None):
        history, static = x[:, :, :self.variables], x[:, -1:, self.variables:]
        future = x.new_zeros(x.shape[0], self.forecast, self.variables, *x.shape[-2:])
        window = torch.cat((history, future), dim=1)
        mask = torch.arange(window.shape[1], device=x.device)[None, :, None, None, None] < self.history
        output = self.sample_inpaint(window, mask, static, steps, generator)
        return output[:, self.history:]


if __name__ == "__main__":
    from argparse import Namespace

    from .config import WIND_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    options = WIND_Config().model_config
    options.update(total_seq=[1, 2], img_size=[16, 16], out_category=["t2m", "u10", "v10"],
                   data_stride=1, wind_width=12, wind_heads=2, wind_depth=1)
    model = VideoPrior(Namespace(**options)).eval()
    history = torch.randn(1, 1, 5, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert output.shape == (1, 2, 3, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"WIND observation-conditioned forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
