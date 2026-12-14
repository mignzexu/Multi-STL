"""Wind-speed error diffusion conditioned on a deterministic forecast."""

import math
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from ..DiffCast.DiffCast_model import (
    AttentionResidual, ResBlock, SinusoidalTime, SpatialAttention, SpatialRMSNorm, TemporalAttention, _down, _up,
)


class WindUNet(nn.Module):
    def __init__(self, frames, width, multipliers):
        super().__init__()
        if frames < 1 or width < 8 or width % 8 or len(multipliers) < 2 or min(multipliers) < 1:
            raise ValueError("DiffWind requires positive frames and scales and a width divisible by eight")
        block = partial(ResBlock, normalization=SpatialRMSNorm)
        self.frames = frames
        self.init_conv = nn.Conv2d(2 * frames, width, 3, padding=1)
        time_width = 4 * width
        self.time_mlp = nn.Sequential(
            SinusoidalTime(width), nn.Linear(width, time_width), nn.GELU(), nn.Linear(time_width, time_width),
        )
        widths = (width, *(width * multiplier for multiplier in multipliers))
        scales = tuple(zip(widths, widths[1:]))
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        for index, (small, large) in enumerate(scales):
            transition = _down(small, large) if index + 1 < len(scales) else nn.Conv2d(small, large, 3, padding=1)
            self.downs.append(nn.ModuleList((
                block(small, small, time_width), block(small, small, time_width),
                AttentionResidual(small, TemporalAttention), transition,
            )))
        mid = widths[-1]
        self.mid_block1 = block(mid, mid, time_width)
        self.mid_attn = AttentionResidual(mid, SpatialAttention)
        self.mid_block2 = block(mid, mid, time_width)
        for index, (small, large) in enumerate(reversed(scales)):
            transition = _up(large, small) if index + 1 < len(scales) else nn.Conv2d(large, small, 3, padding=1)
            self.ups.append(nn.ModuleList((
                block(large + small, large, time_width), block(large + small, large, time_width),
                AttentionResidual(large, TemporalAttention), transition,
            )))
        self.final_res_block = block(2 * width, width, time_width)
        self.final_conv = nn.Conv2d(width, frames, 1)

    def forward(self, noisy, time, forecast):
        features = self.init_conv(torch.cat((forecast.flatten(1, 2), noisy.flatten(1, 2)), dim=1))
        initial = features
        embedding = self.time_mlp(time)
        skips = []
        for first, second, attention, downsample in self.downs:
            features = first(features, embedding)
            skips.append(features)
            features = second(features, embedding)
            features = features + attention(features)
            skips.append(features)
            features = downsample(features)
        features = self.mid_block1(features, embedding)
        features = self.mid_block2(features + self.mid_attn(features), embedding)
        for first, second, attention, upsample in self.ups:
            features = first(torch.cat((features, skips.pop()), dim=1), embedding)
            features = second(torch.cat((features, skips.pop()), dim=1), embedding)
            features = upsample(features + attention(features))
        return self.final_conv(self.final_res_block(torch.cat((features, initial), dim=1), embedding)).unsqueeze(2)


class ForecastErrors(nn.Module):
    def __init__(self, backbone, configs):
        super().__init__()
        cfg = configs
        self.backbone = backbone
        self.frame_hours = cfg.data_stride
        self.timesteps = cfg.diffwind_timesteps
        if self.timesteps < 2:
            raise ValueError("DiffWind requires at least two diffusion timesteps")
        multipliers = cfg.diffwind_multipliers
        self.denoiser = WindUNet(cfg.total_seq[1], cfg.diffwind_width, multipliers)
        factor = 2 ** (len(multipliers) - 1)
        if any(size < factor or size % factor for size in cfg.img_size):
            raise ValueError("DiffWind grid must be divisible by the U-Net downsampling factor")
        metric = cfg.std_params["metric"]
        mean, std = (torch.as_tensor(metric[name]).item() for name in ("mean", "std"))
        if not math.isfinite(mean) or not math.isfinite(std) or std <= 0:
            raise ValueError("DiffWind requires valid scalar wind-speed standardization")
        self.zero = -mean / std

        grid = torch.linspace(0, 1, self.timesteps + 1, dtype=torch.float64)
        survival = ((grid + 0.008) / 1.008 * (math.pi / 2)).cos().square()
        betas = (1 - survival[1:] / survival[:-1]).clamp(0, 0.999)
        cumulative = (1 - betas).cumprod(0).float()
        self.register_buffer("alphas", cumulative)

    def baseline(self, history):
        forecast = self.backbone(history)
        if isinstance(forecast, dict):
            forecast = forecast["pred"]
        if tuple(forecast.shape[1:]) != (self.denoiser.frames, 1, *history.shape[-2:]):
            raise ValueError("DiffWind backbone must provide the complete wind-speed forecast block")
        return forecast.float()

    def training_loss(self, history, target, generator=None):
        with torch.no_grad():
            condition = self.baseline(history)
        error = condition - target
        options = {"device": error.device, "generator": generator}
        time = torch.randint(self.timesteps, (error.shape[0],), **options)
        alpha = self.alphas[time].view(-1, 1, 1, 1, 1)
        noise = torch.randn(error.shape, **options)
        noisy = alpha.sqrt() * error + (1 - alpha).sqrt() * noise
        estimate = self.denoiser(noisy, time, condition)
        squared = F.mse_loss(estimate.float(), error, reduction="none")
        return (squared * (alpha / (1 - alpha))).mean()

    @torch.no_grad()
    def sample_error(self, condition, steps, generator=None):
        if not 1 <= steps <= self.timesteps:
            raise ValueError("DiffWind sampling steps must be within the trained schedule")
        noisy = torch.randn(condition.shape, device=condition.device, generator=generator)
        indices = torch.linspace(-1, self.timesteps - 1, steps + 1).int().flip(0).tolist()
        for time, following in zip(indices, indices[1:]):
            index = torch.full((noisy.shape[0],), time, dtype=torch.long, device=noisy.device)
            estimate = self.denoiser(noisy, index, condition).float()
            if following < 0:
                return estimate
            alpha, next_alpha = self.alphas[time], self.alphas[following]
            noise = (noisy - alpha.sqrt() * estimate) / (1 - alpha).sqrt()
            noisy = next_alpha.sqrt() * estimate + (1 - next_alpha).sqrt() * noise

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None):
        condition = self.baseline(history)
        return (condition - self.sample_error(condition, steps, generator)).clamp_min(self.zero)


if __name__ == "__main__":
    from argparse import Namespace

    from ..SimVP_gSTA.config import gSTA_Config
    from ..SimVP_gSTA.gSTA_model import gSTA_Model
    from .config import DiffWind_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    backbone_cfg = gSTA_Config().model_config | {
        "total_seq": [2, 2], "img_size": [16, 16], "in_category": ["w10_speed"], "out_category": ["w10_speed"],
        "hid_S": 8, "hid_T": 16, "N_T": 2, "mlp_ratio": 2, "drop_path": 0.0, "gpu_count": 0,
    }
    backbone = gSTA_Model(Namespace(**backbone_cfg)).eval().requires_grad_(False)
    options = DiffWind_Config().model_config
    options.update(total_seq=[2, 2], img_size=[16, 16], data_stride=1, diffwind_width=8,
                   diffwind_multipliers=[1, 2, 2, 2], diffwind_timesteps=8,
                   std_params={"metric": {"mean": [5.0], "std": [2.0]}})
    model = ForecastErrors(backbone, Namespace(**options)).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert (output >= model.zero).all()
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"DiffWind signed-error forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
