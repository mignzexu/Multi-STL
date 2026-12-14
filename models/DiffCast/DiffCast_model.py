"""Residual-fragment diffusion and global temporal U-Net for DiffCast."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class SinusoidalTime(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.width = width

    def forward(self, t):
        half = self.width // 2
        frequency = torch.arange(half, device=t.device) * (-math.log(10000) / (half - 1))
        phase = t[:, None] * frequency.exp()
        return torch.cat((phase.sin(), phase.cos()), dim=1)


class FeatureBlock(nn.Module):
    def __init__(self, width, output, normalization=None):
        super().__init__()
        self.proj = nn.Conv2d(width, output, 3, padding=1)
        self.norm = nn.GroupNorm(8, output) if normalization is None else normalization(output)

    def forward(self, x, modulation=None):
        hidden = self.norm(self.proj(x))
        if modulation is not None:
            scale, shift = modulation
            hidden = hidden * (1 + scale) + shift
        return F.silu(hidden)


class ResBlock(nn.Module):
    def __init__(self, width, output, embedding=None, normalization=None):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(embedding, output * 2)) if embedding else None
        self.block1 = FeatureBlock(width, output, normalization)
        self.block2 = FeatureBlock(output, output, normalization)
        self.res_conv = nn.Conv2d(width, output, 1) if width != output else nn.Identity()

    def forward(self, x, embedding=None):
        modulation = None if self.mlp is None else self.mlp(embedding)[:, :, None, None].chunk(2, dim=1)
        return self.block2(self.block1(x, modulation)) + self.res_conv(x)


class TemporalGate(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv0 = nn.Conv2d(width, width, 5, padding=2, groups=width)
        self.conv_spatial = nn.Conv2d(width, width, 7, padding=9, dilation=3, groups=width)
        self.conv1 = nn.Conv2d(width, width, 1)
        compressed = width // max(4, width // 16)
        self.fc = nn.Sequential(nn.Linear(width, compressed, bias=False), nn.ReLU(),
                                nn.Linear(compressed, width, bias=False), nn.Sigmoid())

    def forward(self, x):
        channel_weight = self.fc(x.mean(dim=(-2, -1)))[:, :, None, None]
        return x * self.conv1(self.conv_spatial(self.conv0(x))) * channel_weight


class TemporalAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.proj_1 = nn.Conv2d(width, width, 1)
        self.spatial_gating_unit = TemporalGate(width)
        self.proj_2 = nn.Conv2d(width, width, 1)

    def forward(self, x):
        return x + self.proj_2(self.spatial_gating_unit(F.gelu(self.proj_1(x))))


class SpatialAttention(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.to_qkv = nn.Conv2d(width, 384, 1, bias=False)
        self.to_out = nn.Conv2d(128, width, 1)

    def forward(self, x):
        batch, _, height, width = x.shape
        q, k, v = self.to_qkv(x).reshape(batch, 3, 4, 32, height * width).unbind(1)
        result = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return self.to_out(result.transpose(-1, -2).reshape(batch, 128, height, width))


class SpatialRMSNorm(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, width, 1, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * math.sqrt(x.shape[1])


class PreNorm(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.norm = SpatialRMSNorm(width)
        self.fn = attention

    def forward(self, x):
        return self.fn(self.norm(x))


class AttentionResidual(nn.Module):
    def __init__(self, width, attention):
        super().__init__()
        self.fn = PreNorm(width, attention(width))

    def forward(self, x):
        return x + self.fn(x)


class SpaceToDepth(nn.Module):
    def forward(self, x):
        return F.pixel_unshuffle(x, 2)


def _down(width, output):
    return nn.Sequential(SpaceToDepth(), nn.Conv2d(4 * width, output, 1))


def _up(width, output):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(width, output, 3, padding=1))


class ConvGRU(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.conv_gates = nn.ModuleList([nn.Conv2d(width * 2, width * 2, 3, padding=1)])
        self.conv_cans = nn.ModuleList([nn.Conv2d(width * 2, width, 3, padding=1)])

    def forward(self, features, state):
        if state is None:
            state = torch.zeros_like(features)
        reset, update = self.conv_gates[0](torch.cat((features, state), dim=1)).sigmoid().chunk(2, dim=1)
        candidate = self.conv_cans[0](torch.cat((features, reset * state), dim=1)).tanh()
        return state * (1 - update) + candidate * update


class GlobalNet(nn.Module):
    def __init__(self, channels, widths):
        super().__init__()
        self.init_conv = nn.Conv2d(channels, widths[0], 7, padding=3)
        self.downs = nn.ModuleList()
        for level, (width, output) in enumerate(zip(widths, widths[1:])):
            downsample = _down(width, output) if level < len(widths) - 2 else nn.Identity()
            self.downs.append(nn.ModuleList((ResBlock(width, width), ConvGRU(width), downsample)))

    def forward(self, observations, forecast):
        states = [None] * len(self.downs)
        local = None
        for i, frame in enumerate(torch.cat((observations, forecast), dim=1).unbind(1)):
            x = self.init_conv(frame)
            for j, (block, gru, downsample) in enumerate(self.downs):
                states[j] = gru(block(x), states[j])
                x = downsample(states[j])
            if i + 1 == observations.shape[1]:
                local = tuple(states)
        return local, tuple(states)


class GTUNet(nn.Module):
    def __init__(self, channels, fragment, widths):
        super().__init__()
        base = widths[0]
        self.channels = channels
        self.fragment = fragment
        self.init_conv = nn.Conv2d(2 * fragment * channels, base, 7, padding=3)
        embedding = 4 * base
        self.time_mlp = nn.Sequential(SinusoidalTime(base), nn.Linear(base, embedding), nn.GELU(), nn.Linear(embedding, embedding))
        self.frag_idx_mlp = nn.Sequential(SinusoidalTime(base), nn.Linear(base, embedding), nn.GELU(), nn.Linear(embedding, embedding))

        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        transitions = tuple(zip(widths, widths[1:]))
        for i, (width, output) in enumerate(transitions):
            downsample = _down(width, output) if i + 1 < len(transitions) else nn.Conv2d(width, output, 3, padding=1)
            self.downs.append(nn.ModuleList((ResBlock(width * 2, width, 2 * embedding),
                                            ResBlock(width, width, 2 * embedding),
                                            AttentionResidual(width, TemporalAttention), downsample)))
        mid = widths[-1]
        self.mid_block1 = ResBlock(mid, mid, 2 * embedding)
        self.mid_attn = AttentionResidual(mid, SpatialAttention)
        self.mid_block2 = ResBlock(mid, mid, 2 * embedding)
        for i, (width, output) in enumerate(reversed(transitions)):
            upsample = _up(output, width) if i + 1 < len(transitions) else nn.Conv2d(output, width, 3, padding=1)
            self.ups.append(nn.ModuleList((ResBlock(output + width, output, 2 * embedding),
                                           ResBlock(output + width, output, 2 * embedding),
                                           AttentionResidual(output, TemporalAttention), upsample)))
        self.final_res_block = ResBlock(base * 2, base, 2 * embedding)
        self.final_conv = nn.Conv2d(base, fragment * channels, 1)

    def forward(self, noisy, time, previous, context, fragment_index):
        x = self.init_conv(torch.cat((previous.flatten(1, 2), noisy.flatten(1, 2)), dim=1))
        initial = x
        embedding = torch.cat((self.time_mlp(time), self.frag_idx_mlp(fragment_index)), dim=1)
        skips = []
        for i, (first, second, attn, downsample) in enumerate(self.downs):
            x = first(torch.cat((x, context[i]), dim=1), embedding)
            skips.append(x)
            x = attn(second(x, embedding))
            skips.append(x)
            x = downsample(x)
        x = self.mid_block2(self.mid_attn(self.mid_block1(x, embedding)), embedding)
        for first, second, attn, upsample in self.ups:
            x = first(torch.cat((x, skips.pop()), dim=1), embedding)
            x = second(torch.cat((x, skips.pop()), dim=1), embedding)
            x = upsample(attn(x))
        result = self.final_conv(self.final_res_block(torch.cat((x, initial), dim=1), embedding))
        return result.unflatten(1, (self.fragment, self.channels))


class DiffCastNet(nn.Module):
    def __init__(self, backbone, channels, fragment, filters, timesteps, loss_alpha, objective="epsilon"):
        super().__init__()
        if min(channels, fragment) < 1 or filters < 8 or filters % 8 or timesteps < 2:
            raise ValueError("DiffCast requires positive channels/fragments, filters divisible by eight and at least two timesteps")
        if not 0 < loss_alpha <= 1 or objective not in {"epsilon", "v"}:
            raise ValueError("DiffCast expects loss_alpha in (0,1] and the epsilon or v objective")
        widths = (filters, filters, 2 * filters, 4 * filters, 8 * filters)
        self.backbone = backbone
        self.model = GTUNet(channels, fragment, widths)
        self.ctx_net = GlobalNet(channels, widths)
        self.fragment = fragment
        self.timesteps = timesteps
        self.loss_alpha = loss_alpha
        self.objective = objective
        grid = torch.linspace(-3, 3, timesteps + 1, dtype=torch.float64).sigmoid()
        survival = (grid[-1] - grid) / (grid[-1] - grid[0])
        betas = (1 - survival[1:] / survival[:-1]).clamp(0, 0.999)
        self.register_buffer("alphas_cumprod", (1 - betas).cumprod(0).float())

    def _forecast_and_context(self, x):
        baseline = self.backbone(x)
        if isinstance(baseline, dict):
            baseline = baseline["pred"]
        if baseline.ndim != 5 or baseline.shape[1] % self.fragment or baseline.shape[2:] != x.shape[2:]:
            raise ValueError("Backbone forecasts must have complete fragments and the same channels and grid as the input")
        return baseline, self.ctx_net(x, baseline)

    def training_loss(self, x, y, generator=None):
        baseline, (local, global_context) = self._forecast_and_context(x)
        if y.shape != baseline.shape:
            raise ValueError(f"DiffCast target shape {tuple(y.shape)} differs from backbone {tuple(baseline.shape)}")
        residual = y - baseline
        previous = torch.zeros_like(residual[:, :self.fragment])
        losses = []
        for idx, clean in enumerate(residual.split(self.fragment, dim=1)):
            t = torch.randint(self.timesteps, (x.shape[0],), device=x.device, generator=generator)
            alpha = self.alphas_cumprod[t].view(-1, 1, 1, 1, 1)
            noise = torch.randn(clean.shape, device=x.device, generator=generator)
            noisy = alpha.sqrt() * clean + (1 - alpha).sqrt() * noise
            target = noise if self.objective == "epsilon" else alpha.sqrt() * noise - (1 - alpha).sqrt() * clean
            estimate = self.model(noisy, t, previous, local if idx == 0 else global_context, torch.full_like(t, idx))
            losses.append(F.mse_loss(estimate, target))
            previous = clean
        return self.loss_alpha * torch.stack(losses).sum() + (1 - self.loss_alpha) * F.mse_loss(baseline, y)

    def _sample_fragment(self, previous, context, index, steps, generator):
        sample = torch.randn(previous.shape, device=previous.device, generator=generator)
        indices = torch.linspace(-1, self.timesteps - 1, steps + 1).long().flip(0).tolist()
        fragment_index = torch.full((sample.shape[0],), index, device=sample.device, dtype=torch.long)
        for step, following in zip(indices, indices[1:]):
            alpha = self.alphas_cumprod[step]
            prediction = self.model(sample, torch.full_like(fragment_index, step), previous, context, fragment_index)
            if self.objective == "v":
                clean = alpha.sqrt() * sample - (1 - alpha).sqrt() * prediction
                noise = alpha.sqrt() * prediction + (1 - alpha).sqrt() * sample
            else:
                noise = prediction
                clean = (sample - (1 - alpha).sqrt() * noise) / alpha.sqrt()
            if following < 0:
                return clean
            next_alpha = self.alphas_cumprod[following]
            sample = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * noise

    @torch.no_grad()
    def sample_block(self, x, steps, generator=None):
        if not 1 <= steps <= self.timesteps:
            raise ValueError("DiffCast sampling steps must be between one and the trained noise levels")
        baseline, (local, global_context) = self._forecast_and_context(x)
        previous = torch.zeros_like(baseline[:, :self.fragment])
        predictions = []
        for idx, motion in enumerate(baseline.split(self.fragment, dim=1)):
            previous = self._sample_fragment(previous, local if idx == 0 else global_context, idx, steps, generator)
            predictions.append(motion + previous)
        return torch.cat(predictions, dim=1)


if __name__ == "__main__":
    from argparse import Namespace

    from ..SimVP_gSTA.config import gSTA_Config
    from ..SimVP_gSTA.gSTA_model import gSTA_Model

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    backbone_cfg = gSTA_Config().model_config | {
        "total_seq": [2, 2], "img_size": [16, 16], "in_category": ["tp"], "out_category": ["tp"],
        "hid_S": 8, "hid_T": 16, "N_T": 2, "mlp_ratio": 2, "drop_path": 0.0, "gpu_count": 0,
    }
    backbone = gSTA_Model(Namespace(**backbone_cfg)).eval().requires_grad_(False)
    model = DiffCastNet(backbone, channels=1, fragment=1, filters=8, timesteps=8, loss_alpha=1.0).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"DiffCast forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
