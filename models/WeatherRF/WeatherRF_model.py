"""WeatherBench implementation of FREUD and masked latent rectified flow."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..CasCast.CasCast_model import DiffusionTime, FeedForward, TokenAttention


class SpatialBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.attention_norm = nn.LayerNorm(width)
        self.attention = TokenAttention(width, heads)
        self.mlp_norm = nn.LayerNorm(width)
        self.mlp = FeedForward(width)

    def forward(self, tokens):
        tokens = tokens + self.attention(self.attention_norm(tokens))
        return tokens + self.mlp(self.mlp_norm(tokens))


class SpaceTimeBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.spatial = SpatialBlock(width, heads)
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal = TokenAttention(width, heads)

    def forward(self, tokens):
        batch, frames, tiles, width = tokens.shape
        spatial = self.spatial(tokens.flatten(0, 1)).reshape(batch, frames, tiles, width)
        timeline = spatial.transpose(1, 2).reshape(batch * tiles, frames, width)
        update = self.temporal(self.temporal_norm(timeline))
        return (timeline + update).reshape(batch, tiles, frames, width).transpose(1, 2)


class FlowTransformer(nn.Module):
    def __init__(self, channels, grid, patch, condition_channels, frames, width, heads, depth):
        super().__init__()
        if patch < 1 or min(grid) < patch or any(size % patch for size in grid):
            raise ValueError("Weather-RF patch size must divide the input grid")
        if heads < 1 or width < heads or width % heads or depth < 1 or frames < 1:
            raise ValueError("Invalid Weather-RF transformer dimensions")
        self.grid = grid
        self.patch = patch
        self.channels = channels
        self.rows, self.cols = (size // patch for size in grid)
        self.input = nn.Conv2d(channels, width, patch, stride=patch)
        self.condition = nn.Conv2d(condition_channels, width, 1) if condition_channels else None
        self.spatial_position = nn.Parameter(torch.empty(1, 1, self.rows * self.cols, width))
        self.temporal_position = nn.Parameter(torch.empty(1, frames, 1, width))
        nn.init.normal_(self.spatial_position, std=0.02)
        nn.init.normal_(self.temporal_position, std=0.02)
        self.time = DiffusionTime(width)
        self.blocks = nn.ModuleList(SpaceTimeBlock(width, heads) for _ in range(depth))
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels * patch ** 2))

    def forward(self, noisy, time, condition=None):
        batch, frames = noisy.shape[:2]
        if frames > self.temporal_position.shape[1] or tuple(noisy.shape[-2:]) != tuple(self.grid):
            raise ValueError("Weather-RF received a longer sequence or different grid than configured")
        tokens = self.input(noisy.flatten(0, 1))
        if self.condition is not None:
            tokens = tokens + self.condition(condition.flatten(0, 1))
        tokens = tokens.flatten(2).transpose(1, 2).unflatten(0, (batch, frames))
        time_embedding = self.time(time.flatten() * 1000).unflatten(0, (batch, frames))
        tokens = tokens + time_embedding[:, :, None] + self.spatial_position + self.temporal_position[:, :frames]
        for block in self.blocks:
            tokens = block(tokens)
        pixels = self.output(tokens).reshape(
            batch, frames, self.rows, self.cols, self.patch, self.patch, self.channels,
        )
        return pixels.permute(0, 1, 6, 2, 4, 3, 5).reshape(batch, frames, self.channels, *self.grid)


class FreudCodec(nn.Module):
    def __init__(self, configs):
        super().__init__()
        cfg = configs
        self.grid = tuple(cfg.img_size)
        self.patch = cfg.weather_rf_patch
        self.latent_channels = cfg.weather_rf_latent_channels
        self.noise_scale = cfg.weather_rf_tanh_noise
        self.max_frames = sum(cfg.total_seq)
        width, heads = cfg.weather_rf_width, cfg.weather_rf_heads
        if not math.isfinite(self.noise_scale) or self.noise_scale < 0 or self.latent_channels < 1:
            raise ValueError("Weather-RF needs a finite nonnegative tanh noise scale and positive latent channels")
        if cfg.weather_rf_encoder_depth < 1:
            raise ValueError("Weather-RF frame encoder needs at least one transformer layer")
        self.decoder = FlowTransformer(
            1, self.grid, self.patch, self.latent_channels, self.max_frames,
            width, heads, cfg.weather_rf_depth,
        )
        self.latent_grid = (self.decoder.rows, self.decoder.cols)
        self.embedding = nn.Conv2d(1, width, self.patch, stride=self.patch)
        self.position = nn.Parameter(torch.empty(1, math.prod(self.latent_grid), width))
        nn.init.normal_(self.position, std=0.02)
        self.encoder = nn.ModuleList(
            SpatialBlock(width, heads) for _ in range(cfg.weather_rf_encoder_depth)
        )
        self.compress = nn.Linear(width, self.latent_channels)

    def encode(self, frames, *, stochastic=False, generator=None):
        if frames.ndim != 5 or frames.shape[2] != 1 or tuple(frames.shape[-2:]) != self.grid:
            raise ValueError("FREUD expects [B,T,1,H,W] on its training grid")
        tokens = self.embedding(frames.flatten(0, 1)).flatten(2).transpose(1, 2) + self.position
        for block in self.encoder:
            tokens = block(tokens)
        latent = self.compress(tokens).transpose(1, 2).reshape(
            *frames.shape[:2], self.latent_channels, *self.latent_grid,
        ).float().tanh()
        if stochastic and self.noise_scale:
            latent = latent + self.noise_scale * torch.randn(latent.shape, device=latent.device, generator=generator)
        return latent

    def training_loss(self, frames, generator=None):
        frames = frames.float()
        condition = self.encode(frames, stochastic=self.training, generator=generator)
        time = torch.rand((frames.shape[0], 1), device=frames.device, generator=generator).expand(-1, frames.shape[1])
        noise = torch.randn(frames.shape, device=frames.device, generator=generator)
        noisy = torch.lerp(frames, noise, time[:, :, None, None, None])
        return F.mse_loss(self.decoder(noisy, time, condition), noise - frames)

    @torch.no_grad()
    def decode(self, latent, steps, generator=None):
        if steps < 1:
            raise ValueError("Weather-RF decoder requires at least one integration step")
        shape = (*latent.shape[:2], 1, *self.grid)
        pixels = torch.randn(shape, device=latent.device, generator=generator)
        for index in range(steps, 0, -1):
            time = torch.full(latent.shape[:2], index / steps, device=latent.device)
            pixels = pixels - self.decoder(pixels, time, latent) / steps
        return pixels


class LatentFlow(nn.Module):
    def __init__(self, codec, configs):
        super().__init__()
        cfg = configs
        self.codec = codec
        self.history, self.forecast = cfg.total_seq
        if min(self.history, self.forecast) < 1 or self.history + self.forecast > codec.model.max_frames:
            raise ValueError("Weather-RF forecast window must fit within the FREUD decoder window")
        self.unconditional_probability = cfg.weather_rf_unconditional_probability
        self.latent_scale = cfg.weather_rf_latent_scale
        self.decode_steps = cfg.weather_rf_decode_steps
        if not 0 <= self.unconditional_probability <= 1 or not math.isfinite(self.latent_scale) or self.latent_scale <= 0:
            raise ValueError("Invalid Weather-RF unconditional probability or latent scale")
        if self.decode_steps < 1:
            raise ValueError("Weather-RF decoder requires at least one integration step")
        self.backbone = FlowTransformer(
            codec.model.latent_channels, codec.model.latent_grid, 1, 0, self.history + self.forecast,
            cfg.weather_rf_width, cfg.weather_rf_heads, cfg.weather_rf_depth,
        )

    def _random_observations(self, latent, generator):
        batch, frames = latent.shape[:2]
        options = {"device": latent.device, "generator": generator}
        count = torch.randint(1, self.history + 1, (batch, 1), **options)
        ranks = torch.rand((batch, frames), **options).argsort(dim=1).argsort(dim=1)
        keep = torch.rand((batch, 1), **options) >= self.unconditional_probability
        return (ranks < count) & keep

    def training_loss(self, history, target, generator=None):
        if (history.shape[1], target.shape[1]) != (self.history, self.forecast):
            raise ValueError("Weather-RF training requires its configured history and forecast windows")
        with torch.no_grad():
            latent = self.codec.model.encode(torch.cat((history, target), dim=1)) * self.latent_scale
        observed = self._random_observations(latent, generator)
        time = torch.randn((latent.shape[0], 1), device=latent.device, generator=generator).sigmoid()
        time = time.expand_as(observed).masked_fill(observed, 0)
        noise = torch.randn(latent.shape, device=latent.device, generator=generator)
        noisy = torch.lerp(latent, noise, time[:, :, None, None, None])
        error = (self.backbone(noisy, time) - (noise - latent)).float().square().mean(dim=(2, 3, 4))
        return (error.masked_fill(observed, 0).sum(dim=1) / (~observed).sum(dim=1)).mean()

    @torch.no_grad()
    def sample_latents(self, values, observed, steps, generator=None):
        if observed.shape != values.shape[:2] or observed.dtype != torch.bool or steps < 1:
            raise ValueError("Weather-RF expects a Boolean [B,T] observation mask and positive integration steps")
        noise = torch.randn(values.shape, device=values.device, dtype=values.dtype, generator=generator)
        mask = observed[:, :, None, None, None]
        latent = torch.where(mask, values, noise)
        for index in range(steps, 0, -1):
            time = torch.full(values.shape[:2], index / steps, device=values.device).masked_fill(observed, 0)
            proposal = latent - self.backbone(latent, time) / steps
            latent = torch.where(mask, values, proposal)
        return latent

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None, *, observed=None):
        if not 1 <= history.shape[1] <= self.history:
            raise ValueError("Weather-RF history must contain between one and the trained number of frames")
        latent = self.codec.model.encode(history) * self.latent_scale
        future = latent.new_zeros(latent.shape[0], self.forecast, *latent.shape[2:])
        if observed is None:
            observed = torch.ones(latent.shape[:2], device=latent.device, dtype=torch.bool)
        if observed.shape != latent.shape[:2] or observed.dtype != torch.bool:
            raise ValueError("Weather-RF history mask must be Boolean with shape [B,T]")
        full_mask = F.pad(observed.to(latent.device), (0, self.forecast), value=False)
        sampled = self.sample_latents(torch.cat((latent, future), dim=1), full_mask, steps, generator)
        decoded = self.codec.model.decode(sampled / self.latent_scale, self.decode_steps, generator)
        return decoded[:, -self.forecast:]


if __name__ == "__main__":
    from argparse import Namespace

    from .config import WeatherRF_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    codec_options = WeatherRF_Config(None, "Stage1").model_config
    codec_options.update(total_seq=[2, 2], img_size=[16, 16], weather_rf_width=16, weather_rf_heads=2,
                         weather_rf_depth=1, weather_rf_encoder_depth=1, weather_rf_latent_channels=2)
    codec = nn.ModuleDict({"model": FreudCodec(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = WeatherRF_Config(None, "Stage2").model_config
    options.update(total_seq=[2, 2], weather_rf_width=16, weather_rf_heads=2,
                   weather_rf_depth=1, weather_rf_decode_steps=2)
    model = LatentFlow(codec, Namespace(**options)).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    mask = torch.tensor([[True, False]])
    output = model.sample_block(history, steps=2, generator=generator, observed=mask)
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"Weather-RF FREUD and masked latent forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
