"""CEF lead-time ensembles with a state layout compatible with published weights.

The checkpoint model combines a Song-style U-Net with EDM preconditioning.
Forecast time and diffusion noise are separate Fourier conditions.
"""

import math
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from models.CEF.utils import latitude_weights
else:
    from .utils import latitude_weights


class GridConv(nn.Module):
    """Convolve on a grid with periodic longitude and zero-padded latitude."""

    def __init__(self, in_channels, out_channels, kernel=3, *, scale=None, fused=False, gain=1):
        super().__init__()
        self.scale = scale
        self.fused = fused
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, kernel, kernel))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_uniform_(self.weight, gain=gain)
        taps = torch.tensor([1., 3., 3., 1.]) / 8
        self.register_buffer("resample_filter", torch.outer(taps, taps)[None, None] if scale else None)

    @staticmethod
    def _longitude_pad(x, pad):
        return F.pad(x, (pad, pad, 0, 0), mode="circular") if pad else x

    def forward(self, x):
        weight = self.weight.to(x.dtype)
        pad = weight.shape[-1] // 2
        if self.scale == "down":
            if self.fused:
                x = F.conv2d(self._longitude_pad(x, pad + 1), weight, padding=(pad + 1, 0))
            else:
                x = self._longitude_pad(x, 1)
            kernel = self.resample_filter.to(x.dtype).expand(x.shape[1], -1, -1, -1)
            x = F.conv2d(x, kernel, stride=2, padding=0 if self.fused else (1, 0), groups=x.shape[1])
        elif self.scale == "up":
            kernel = (4 * self.resample_filter).to(x.dtype).expand(x.shape[1], -1, -1, -1)
            x = F.conv_transpose2d(self._longitude_pad(x, 1), kernel, stride=2, padding=(1, 3), groups=x.shape[1])
        if not self.fused:
            x = F.conv2d(self._longitude_pad(x, pad), weight, padding=(pad, 0))
        return x + self.bias.to(x.dtype)[None, :, None, None]


def _norm(channels):
    return nn.GroupNorm(min(32, channels // 4), channels, eps=1e-6)


def _linear(channels, output):
    layer = nn.Linear(channels, output)
    nn.init.xavier_uniform_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


class ConditionedBlock(nn.Module):
    def __init__(self, channels, output, embedding, *, scale=None, attention=False):
        super().__init__()
        self.norm0 = _norm(channels)
        self.conv0 = GridConv(channels, output, scale=scale)
        self.affine = _linear(embedding, output)
        self.norm1 = _norm(output)
        self.conv1 = GridConv(output, output, gain=1e-5)
        self.skip = GridConv(channels, output, 1, scale=scale) if scale or channels != output else nn.Identity()
        self.attention = attention
        if attention:
            self.norm2 = _norm(output)
            self.qkv = GridConv(output, output * 3, 1, gain=math.sqrt(0.2))
            self.proj = GridConv(output, output, 1, gain=1e-5)

    def forward(self, x, embedding):
        hidden = self.conv0(F.silu(self.norm0(x)))
        hidden = hidden + self.affine(embedding).to(hidden.dtype)[:, :, None, None]
        hidden = F.dropout(F.silu(self.norm1(hidden)), 0.1, self.training)
        hidden = (self.skip(x) + self.conv1(hidden)) * math.sqrt(0.5)
        if self.attention:
            batch, channels, height, width = hidden.shape
            q, k, v = self.qkv(self.norm2(hidden)).reshape(batch, channels, 3, -1).unbind(2)
            result = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
            hidden = (hidden + self.proj(result.transpose(1, 2).reshape(batch, channels, height, width))) * math.sqrt(0.5)
        return hidden


class FourierFeatures(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.register_buffer("freqs", torch.randn(width // 2) * 16)

    def forward(self, values):
        phase = values[:, None] * (2 * math.pi * self.freqs)
        return torch.cat((phase.sin(), phase.cos()), dim=1)


class WeatherUNet(nn.Module):
    def __init__(self, width, channels, output, filters, time_conditioned, attn_resolutions=(32,)):
        super().__init__()
        embedding = 4 * filters
        attn_resolutions = {int(res) for res in attn_resolutions}
        self.map_noise = FourierFeatures(2 * filters)
        self.map_time = FourierFeatures(2 * filters) if time_conditioned else None
        self.map_layer0 = _linear(2 * filters, embedding)
        self.map_layer1 = _linear(embedding, embedding)
        self.enc = nn.ModuleDict()
        self.dec = nn.ModuleDict()
        hidden, expanded, auxiliary = filters, 2 * filters, channels
        skip_channels = []

        for level in range(3):
            size = width // 2**level
            prefix = f"{size}x{size}"
            if level == 0:
                self.enc[f"{prefix}_conv"] = GridConv(channels, hidden)
            else:
                self.enc[f"{prefix}_down"] = ConditionedBlock(hidden, hidden, embedding, scale="down")
                self.enc[f"{prefix}_aux_residual"] = GridConv(auxiliary, hidden, scale="down", fused=True)
                auxiliary = hidden
            skip_channels.append(hidden)
            for block in range(4):
                self.enc[f"{prefix}_block{block}"] = ConditionedBlock(
                    hidden, expanded, embedding, attention=size in attn_resolutions,
                )
                hidden = expanded
                skip_channels.append(hidden)

        for level in reversed(range(3)):
            size = width // 2**level
            prefix = f"{size}x{size}"
            if level == 2:
                self.dec[f"{prefix}_in0"] = ConditionedBlock(hidden, hidden, embedding, attention=True)
                self.dec[f"{prefix}_in1"] = ConditionedBlock(hidden, hidden, embedding)
            else:
                self.dec[f"{prefix}_up"] = ConditionedBlock(hidden, hidden, embedding, scale="up")
            for block in range(5):
                self.dec[f"{prefix}_block{block}"] = ConditionedBlock(
                    hidden + skip_channels.pop(),
                    expanded,
                    embedding,
                    attention=size in attn_resolutions and block == 4,
                )
                hidden = expanded

        self.dec[f"{width}x{width}_aux_norm"] = _norm(hidden)
        self.dec[f"{width}x{width}_aux_conv"] = GridConv(hidden, output, gain=1e-5)

    def forward(self, x, noise, time):
        embedding = self.map_noise(noise)
        if self.map_time is not None:
            embedding = embedding + self.map_time(time)
        embedding = F.silu(self.map_layer1(F.silu(self.map_layer0(embedding))))

        skips = []
        auxiliary = x
        for name, layer in self.enc.items():
            if name.endswith("_aux_residual"):
                residual = layer(auxiliary)
                if x.device != residual.device:
                    x = x.to(residual.device)
                auxiliary = (x + residual) * math.sqrt(0.5)
                x = skips[-1] = auxiliary
            else:
                x = layer(x, embedding) if isinstance(layer, ConditionedBlock) else layer(x)
                skips.append(x)

        for name, layer in self.dec.items():
            if isinstance(layer, ConditionedBlock):
                if "_block" in name:
                    skip = skips.pop()
                    if skip.device != x.device:
                        skip = skip.to(x.device)
                    x = torch.cat((x, skip), dim=1)
                x = layer(x, embedding)
            else:
                x = layer(x)
                if name.endswith("_aux_norm"):
                    x = F.silu(x)
        return x


class CEFNet(nn.Module):
    def __init__(self, *, channels, static_channels, img_size, filters=32,
                 frame_hours=6, history_hours=6, direct_hours=24, variant="continuous",
                 attn_resolutions=(32,)):
        super().__init__()
        if variant not in {"continuous", "autoregressive", "deterministic"}:
            raise ValueError(f"Unknown CEF variant {variant!r}")
        if min(img_size) < 4 or any(size % 4 for size in img_size) or filters < 4 or filters % 4:
            raise ValueError("CEF requires grid dimensions and filters divisible by four")
        if min(frame_hours, history_hours, direct_hours) <= 0 or history_hours % frame_hours or direct_hours % frame_hours:
            raise ValueError("CEF history and direct horizons must be multiples of frame_hours")
        if variant != "continuous" and direct_hours != frame_hours:
            raise ValueError("CEF iterative variants require one forecast frame per step")

        self.channels = channels
        self.static_channels = static_channels
        self.img_size = tuple(img_size)
        self.frame_hours = frame_hours
        self.history_frames = history_hours // frame_hours + 1
        self.direct_frames = direct_hours // frame_hours
        self.variant = variant
        network_channels = (2 if variant == "deterministic" else 3) * channels + static_channels
        self.model = WeatherUNet(
            img_size[1],
            network_channels,
            channels,
            filters,
            variant == "continuous",
            attn_resolutions=attn_resolutions,
        )

    def _check_history(self, history):
        expected = (self.channels + self.static_channels, *self.img_size)
        if history.ndim != 5 or history.shape[1] < self.history_frames or tuple(history.shape[2:]) != expected:
            raise ValueError(f"CEF expects [B,T,{expected[0]},{expected[1]},{expected[2]}] with T >= {self.history_frames}")

    def condition(self, history):
        current = history[:, -1]
        previous = history[:, -self.history_frames, :self.channels]
        static = current[:, self.channels:]
        if self.static_channels:
            minimum = static.amin(dim=(-2, -1), keepdim=True)
            span = static.amax(dim=(-2, -1), keepdim=True) - minimum
            static = (static - minimum) / torch.where(span > 0, span, 1)
        return torch.cat((current[:, :self.channels], previous, static), dim=1)

    def denoise(self, noisy, sigma, condition, hours):
        sigma = torch.as_tensor(sigma, device=noisy.device, dtype=torch.float32).reshape(-1, 1, 1, 1)
        scale = (1 + sigma.square()).rsqrt()
        noise_time = (sigma.flatten().log() / 4).expand(noisy.shape[0])
        prediction = self.model(torch.cat((noisy * scale, condition), dim=1), noise_time, hours / 240)
        if prediction.device != noisy.device:
            prediction = prediction.to(noisy.device)
        return noisy * scale.square() + prediction.float() * sigma * scale

    def training_loss(self, history, target, lead_stride=1, residual_std=None, generator=None):
        self._check_history(history)
        if target.shape[1] > self.direct_frames or target.shape[1] < lead_stride or lead_stride < 1:
            raise ValueError("CEF training targets must fit in one direct forecast block")
        batch = target.shape[0]
        choices = torch.arange(lead_stride - 1, target.shape[1], lead_stride, device=target.device)
        indices = torch.randint(len(choices), (batch,), device=target.device, generator=generator)
        frames = choices.index_select(0, indices)
        batch_indices = torch.arange(batch, device=target.device)
        truth = target[batch_indices, frames].float()
        hours = ((frames + 1) * self.frame_hours).float()
        conditioning = self.condition(history).float()
        if self.variant == "deterministic":
            prediction = self.model(conditioning, hours / 240, None)
            if prediction.device != truth.device:
                prediction = prediction.to(truth.device)
            error = (prediction.float() - truth).square()
        else:
            fraction = torch.rand((batch, 1, 1, 1), device=truth.device, generator=generator)
            sigma = (0.02 ** (1 / 7) + fraction * (88 ** (1 / 7) - 0.02 ** (1 / 7))) ** 7
            noise = torch.randn(truth.shape, device=truth.device, generator=generator)
            estimate = self.denoise(truth + sigma * noise, sigma, conditioning, hours)
            error = (estimate - truth).square() * (1 + sigma.square()) / sigma.square()
        if residual_std is not None:
            residual_std = residual_std.to(device=error.device, dtype=error.dtype)
            hour_indices = (frames + 1) * self.frame_hours - 1
            error = error / residual_std.index_select(0, hour_indices)[..., None, None]
        return (error * latitude_weights(truth)).sum() / (truth.shape[0] * truth.shape[1])

    def _integrate(self, noise, condition, hours, steps, *,
                   sampler="heun", s_churn=2.5, s_min=0.75, s_max=80.0, s_noise=1.05, generator=None):
        if sampler not in {"heun", "edm"}:
            raise ValueError(f"Unknown CEF sampler {sampler!r}")
        fraction = torch.arange(steps, dtype=torch.float32, device=noise.device) / (steps - 1)
        high, low = 80 ** (1 / 7), 0.03 ** (1 / 7)
        levels = (high + fraction * (low - high)) ** 7
        schedule = torch.cat((levels, levels.new_zeros(1)))
        sample = noise * schedule[0]
        for i in range(steps):
            start, end = schedule[i], schedule[i + 1]
            x_cur = sample
            if sampler == "edm":
                gamma = min(s_churn / steps, math.sqrt(2) - 1) if s_min <= float(start) <= s_max else 0.0
                t_hat = start + gamma * start
                eps = torch.randn(x_cur.shape, device=x_cur.device, dtype=x_cur.dtype, generator=generator)
                x_hat = x_cur + (t_hat.square() - start.square()).clamp_min(0).sqrt() * s_noise * eps
            else:
                t_hat = start
                x_hat = x_cur
            slope = (x_hat - self.denoise(x_hat, t_hat, condition, hours)) / t_hat
            predicted = x_hat + (end - t_hat) * slope
            if i + 1 < steps:
                corrected = (predicted - self.denoise(predicted, end, condition, hours)) / end
                predicted = x_hat + (end - t_hat) * (slope + corrected) / 2
            sample = predicted
        return sample

    @torch.no_grad()
    def sample(self, history, *, frames, members=1, steps=20, alpha=1.0,
               iter_hours=None, sampler="heun", s_churn=2.5, s_min=0.75,
               s_max=80.0, s_noise=1.05, generator=None):
        """Return [B, member, T, C, H, W], rolling each member independently."""
        self._check_history(history)
        if min(frames, members) < 1 or not 0 <= alpha <= 1:
            raise ValueError("CEF requires positive frames and members and alpha in [0, 1]")
        if self.variant != "deterministic" and steps < 2:
            raise ValueError("Diffusion CEF requires at least two sampling steps")
        if self.variant == "deterministic" and members != 1:
            raise ValueError("Deterministic CEF supports one member")
        if sampler not in {"heun", "edm"}:
            raise ValueError(f"Unknown CEF sampler {sampler!r}")
        if s_churn < 0 or s_noise <= 0 or s_min < 0 or s_max < s_min:
            raise ValueError("Invalid EDM stochastic sampler parameters")

        if iter_hours is None:
            step_frames = self.direct_frames
        else:
            if iter_hours <= 0 or iter_hours % self.frame_hours:
                raise ValueError("CEF iter_hours must be a positive multiple of frame_hours")
            step_frames = iter_hours // self.frame_hours
            if not 1 <= step_frames <= self.direct_frames:
                raise ValueError("CEF iter_hours must be within [frame_hours, direct_hours]")

        batch = history.shape[0]
        history = history[:, -self.history_frames:].float().repeat_interleave(members, dim=0)
        static = history[:, -1:, self.channels:]
        shape = (batch * members, self.channels, *self.img_size)
        pieces = []
        for offset in range(0, frames, step_frames):
            conditioning = self.condition(history)
            outputs = []
            for lead in range(1, min(step_frames, frames - offset) + 1):
                hours = history.new_full((shape[0],), lead * self.frame_hours)
                if self.variant == "deterministic":
                    prediction = self.model(conditioning, hours / 240, None)
                    if prediction.device != history.device:
                        prediction = prediction.to(history.device)
                    outputs.append(prediction.float())
                else:
                    if lead == 1:
                        noise = torch.randn(shape, device=history.device, generator=generator)
                    elif alpha < 1:
                        fresh = torch.randn(shape, device=history.device, generator=generator)
                        noise = math.sqrt(alpha) * noise + math.sqrt(1 - alpha) * fresh
                    outputs.append(
                        self._integrate(
                            noise,
                            conditioning,
                            hours,
                            steps,
                            sampler=sampler,
                            s_churn=s_churn,
                            s_min=s_min,
                            s_max=s_max,
                            s_noise=s_noise,
                            generator=generator,
                        )
                    )
            block = torch.stack(outputs, dim=1)
            pieces.append(block)
            feedback = torch.cat((block, static.expand(-1, block.shape[1], -1, -1, -1)), dim=2)
            history = torch.cat((history, feedback), dim=1)[:, -self.history_frames:]
        return torch.cat(pieces, dim=1).reshape(batch, members, frames, self.channels, *self.img_size)


if __name__ == "__main__":
    import sys
    from pathlib import Path

    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from models.CEF.CEF_model import CEFNet as _CEFNet
    else:
        _CEFNet = CEFNet

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    model = _CEFNet(
        channels=3, static_channels=2, img_size=(16, 16), filters=4,
        frame_hours=1, history_hours=1, direct_hours=2,
    ).eval()
    history = torch.randn(1, 2, 5, 16, 16)
    output = model.sample(history, frames=2, members=2, steps=2, generator=generator)
    assert output.shape == (1, 2, 2, 3, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"CEF ensemble: {tuple(history.shape)} -> {tuple(output.shape)}")
