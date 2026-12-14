"""Surface-grid ArchesWeather and conditional residual flow for WeatherBench."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from models.ensemble import latitude_weights
from ..CasCast.CasCast_model import DiffusionTime


class EarthWindowAttention(nn.Module):
    """Latitude-dependent position bias and periodic longitude windows."""

    def __init__(self, grid, width, heads, window, shifted):
        super().__init__()
        h, w = grid
        wh, ww = window
        self.grid = grid
        self.window = window
        self.shift = (wh // 2, ww // 2) if shifted else (0, 0)
        self.rows, self.cols = h // wh, w // ww
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.project = nn.Linear(width, width)
        bias_size = wh ** 2 * (2 * ww - 1)
        self.bias = nn.Parameter(torch.zeros(self.rows, bias_size, heads))
        nn.init.trunc_normal_(self.bias, std=0.02)
        y, x = torch.meshgrid(torch.arange(wh), torch.arange(ww), indexing="ij")
        qy, qx = y.flatten()[:, None], x.flatten()[:, None]
        index = (qy * wh + qy.T) * (2 * ww - 1) + qx - qx.T + ww - 1
        self.register_buffer("position_index", index, persistent=False)
        polar = (torch.arange(h).reshape(self.rows, wh) + self.shift[0] >= h)
        polar = polar[:, :, None].expand(-1, -1, ww).flatten(1)
        self.register_buffer("polar_mask", polar[:, None, :] != polar[:, :, None], persistent=False)

    def forward(self, tokens):
        batch, h, w, width = tokens.shape
        wh, ww = self.window
        shifted = torch.roll(tokens, (-self.shift[0], -self.shift[1]), dims=(1, 2))
        windows = shifted.reshape(batch, self.rows, wh, self.cols, ww, width).transpose(2, 3)
        q, k, v = self.qkv(windows.flatten(3, 4)).reshape(
            batch, self.rows, self.cols, wh * ww, 3, self.heads, width // self.heads,
        ).permute(4, 0, 1, 2, 5, 3, 6).unbind(0)
        bias = self.bias[:, self.position_index].permute(0, 3, 1, 2)
        bias = bias.masked_fill(self.polar_mask[:, None], float("-inf")).to(q.dtype)
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=bias[None, :, None])
        windows = attended.transpose(3, 4).reshape(batch, self.rows, self.cols, wh, ww, width)
        grid = self.project(windows).transpose(2, 3).reshape(batch, h, w, width)
        return torch.roll(grid, self.shift, dims=(1, 2))


class EarthBlock(nn.Module):
    def __init__(self, grid, width, heads, window, time_width, shifted):
        super().__init__()
        self.norm_attn = nn.LayerNorm(width)
        self.norm_mlp = nn.LayerNorm(width)
        self.attention = EarthWindowAttention(grid, width, heads, window, shifted)
        hidden = 2 * width
        self.mlp_in = nn.Linear(width, 2 * hidden)
        self.mlp_out = nn.Linear(hidden, width)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(time_width, 6 * width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, tokens, time):
        shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp = self.modulation(time)[:, None, None].chunk(6, dim=-1)
        query = self.norm_attn(tokens) * (1 + scale_attn) + shift_attn
        tokens = tokens + gate_attn * self.attention(query)
        values, gate = self.mlp_in(self.norm_mlp(tokens) * (1 + scale_mlp) + shift_mlp).chunk(2, dim=-1)
        return tokens + gate_mlp * self.mlp_out(values * F.silu(gate))


class SurfaceArches(nn.Module):
    """Two-resolution encoder-decoder with Earth-specific local attention."""

    def __init__(self, inputs, outputs, configs):
        super().__init__()
        cfg = configs
        self.grid = tuple(cfg.img_size)
        patch, width, heads = cfg.arches_patch, cfg.arches_width, cfg.arches_heads
        window = tuple(cfg.arches_window)
        depths = tuple(cfg.arches_depth)
        if patch < 1 or len(window) != 2 or min(window) < 1 or len(depths) != 4 or min(depths) < 1:
            raise ValueError("ArchesWeather requires positive patch, window and layer depths")
        if heads < 1 or width < heads or width % heads:
            raise ValueError("ArchesWeather width must be divisible by the number of attention heads")
        if any(size < 2 * patch * win or size % (2 * patch * win) for size, win in zip(self.grid, window)):
            raise ValueError("ArchesWeather grid must be divisible by twice the patch size times each window size")
        fine = tuple(size // patch for size in self.grid)
        coarse = tuple(size // 2 for size in fine)
        self.embed = nn.Conv2d(inputs, width, patch, stride=patch)
        self.column = nn.Linear(width, width)
        self.time = DiffusionTime(width)
        self.downsample = nn.Conv2d(width, 2 * width, 2, stride=2)
        self.upsample = nn.ConvTranspose2d(2 * width, width, 2, stride=2)
        self.recover = nn.ConvTranspose2d(2 * width, outputs, patch, stride=patch)

        def layers(grid, dim, count):
            return nn.ModuleList(
                EarthBlock(grid, dim, heads, window, width, shifted=bool(i % 2)) for i in range(count)
            )

        self.encoder = layers(fine, width, depths[0])
        self.coarse_encoder = layers(coarse, 2 * width, depths[1])
        self.coarse_decoder = layers(coarse, 2 * width, depths[2])
        self.decoder = layers(fine, 2 * width, depths[3])

    def forward(self, fields, time):
        embedding = self.time(time * 1000)
        tokens = self.embed(fields).permute(0, 2, 3, 1)
        tokens = tokens + self.column(tokens)
        for block in self.encoder:
            tokens = block(tokens, embedding)
        skip = tokens
        coarse = self.downsample(tokens.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        for block in self.coarse_encoder:
            coarse = block(coarse, embedding)
        for block in self.coarse_decoder:
            coarse = block(coarse, embedding)
        up = self.upsample(coarse.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        tokens = torch.cat((up, skip), dim=-1)
        for block in self.decoder:
            tokens = block(tokens, embedding)
        return self.recover(tokens.permute(0, 3, 1, 2))


class SurfaceForecast(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.channels = len(configs.out_category)
        inputs = configs.total_seq[0] * len(configs.in_category)
        self.network = SurfaceArches(inputs, self.channels, configs)

    def forward(self, history):
        latest = history[:, -1, :self.channels]
        delta = self.network(history.flatten(1, 2), latest.new_zeros(latest.shape[0]))
        return (latest + delta).unsqueeze(1)


class ArchesResidual(nn.Module):
    def __init__(self, source, configs):
        super().__init__()
        self.source = source
        self.channels = len(configs.out_category)
        self.frame_hours = configs.data_stride
        self.scale = configs.arches_residual_scale
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError("ArchesWeatherGen residual scale must be positive")
        inputs = configs.total_seq[0] * len(configs.in_category) + 2 * self.channels
        self.network = SurfaceArches(inputs, self.channels, configs)

    def _estimate(self, history, baseline, noisy, time):
        return self.network(torch.cat((history.flatten(1, 2), baseline, noisy), dim=1), time)

    def training_loss(self, history, target, generator=None):
        with torch.no_grad():
            baseline = self.source(history)[:, 0]
        clean = (target[:, 0] - baseline).float() / self.scale
        time = torch.randn((history.shape[0],), device=history.device, generator=generator).sigmoid()
        time = time.clamp(0.01, 0.99)
        sigma = time[:, None, None, None]
        noise = torch.randn(clean.shape, device=clean.device, generator=generator)
        estimate = self._estimate(history, baseline, torch.lerp(clean, noise, sigma), time)
        weights = (1 - sigma) / sigma
        return ((estimate.float() - clean).square() * weights * latitude_weights(clean)).mean()

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None):
        if steps < 1:
            raise ValueError("ArchesWeatherGen requires at least one integration step")
        baseline = self.source(history)[:, 0]
        state = torch.randn(baseline.shape, device=baseline.device, generator=generator)
        for index in range(steps, 0, -1):
            time = state.new_full((state.shape[0],), index / steps)
            clean = self._estimate(history, baseline, state, time).float()
            state = torch.lerp(state, clean, 1 / index)
        return (baseline + self.scale * state).unsqueeze(1)


if __name__ == "__main__":
    from argparse import Namespace

    from .config import Arches_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    options = Arches_Config(None, "Stage2").model_config
    options.update(total_seq=[2, 1], img_size=[16, 16], in_category=["t2m", "u10", "v10", "orography", "lsm"],
                   out_category=["t2m", "u10", "v10"], data_stride=1,
                   arches_width=8, arches_heads=2, arches_depth=[2, 1, 1, 2])
    cfg = Namespace(**options)
    source = SurfaceForecast(cfg).eval().requires_grad_(False)
    model = ArchesResidual(source, cfg).eval()
    history = torch.randn(1, 2, 5, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert output.shape == (1, 1, 3, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"ArchesWeatherGen backbone and residual forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
