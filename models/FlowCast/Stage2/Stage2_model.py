"""FlowCast (b-rbmp/FlowCast): conditional latent flow and ensemble sampling."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .ensemble import rollout_ensemble
from .upstream.cuboid_transformer_unet import CuboidTransformerUNet


class VelocityField(nn.Module):
    def __init__(self, cfg, codec):
        super().__init__()
        self.channels = codec.latent_channels
        self.start, self.end = cfg.label_idx
        history, future = cfg.total_seq
        height, width = (size // codec.factor for size in cfg.img_size)
        grid = (height, width, self.channels)
        units, heads, depth = cfg.flowcast_base_units, cfg.flowcast_heads, cfg.flowcast_depth
        if not depth or min(depth) < 1 or heads < 1 or units < 4 or units % heads or units % 4:
            raise ValueError("FlowCast requires positive depths and a base width divisible by four and heads")
        self.unet = CuboidTransformerUNet(
            input_shape=(history, *grid), target_shape=(future, *grid),
            base_units=units, depth=depth, num_heads=heads, block_attn_patterns="axial",
            attn_drop=cfg.flowcast_dropout, proj_drop=cfg.flowcast_dropout, ffn_drop=cfg.flowcast_dropout,
            ffn_activation="gelu", padding_type="zeros", checkpoint_level=0, num_global_vectors=0,
        )
        # Only multi-input / subset-output datasets have auxiliary weather fields.
        n_aux = len(cfg.in_category) - len(cfg.out_category)
        self.aux_projection = (nn.Conv2d(n_aux, self.channels, codec.factor, stride=codec.factor)
                               if n_aux else None)

    def pack_history(self, latent, weather):
        if self.aux_projection is None:
            return latent
        auxiliary = torch.cat((weather[:, :, :self.start], weather[:, :, self.end:]), dim=2)
        projected = self.aux_projection(auxiliary.flatten(0, 1))
        projected = projected.unflatten(0, weather.shape[:2]).movedim(2, -1)
        return torch.cat((latent, projected), dim=-1)

    def forward(self, state, time, history):
        observed = history[..., :self.channels]
        if self.aux_projection is not None:
            observed = observed + history[..., self.channels:]
        out = self.unet(time, state, observed)
        if out.device != state.device:
            out = out.to(state.device, non_blocking=True)
        return out


class LatentFlow(nn.Module):
    external_state_prefixes = ("codec.",)

    def __init__(self, cfg, codec):
        super().__init__()
        self.codec = codec  # FrozenCodec keeps its VAE in eval even during training.
        self.field = VelocityField(cfg, codec.model)
        self.ema = deepcopy(self.field).requires_grad_(False).eval()
        self.history_frames, self.block_frames = cfg.total_seq
        self.target_slice = slice(*cfg.label_idx)
        self.sigma = cfg.flowcast_sigma
        self.decay = cfg.flowcast_ema_decay
        if self.sigma < 0 or not 0 <= self.decay < 1:
            raise ValueError("FlowCast needs nonnegative bridge noise and EMA decay in [0, 1)")
        self.register_buffer("latent_mean", torch.tensor(0.0))
        self.register_buffer("latent_std", torch.tensor(1.0))
        self.register_buffer("stats_fitted", torch.tensor(False))

    def train(self, mode=True):
        super().train(mode)
        self.ema.eval()
        return self

    @torch.no_grad()
    def update_ema(self):
        for averaged, current in zip(self.ema.parameters(), self.field.parameters()):
            source = current if current.device == averaged.device else current.to(averaged.device, non_blocking=True)
            averaged.lerp_(source, 1 - self.decay)

    @torch.no_grad()
    def fit_latent_stats(self, histories):
        # Upstream computes moments per (history time, latent channel) over
        # samples and space, then averages those means and standard deviations.
        sums = squares = None
        count = 0
        for history in histories:
            z = self.codec.model.encode(history[:, :, self.target_slice]).double()
            axes = (0, 3, 4)  # [B,T,C,h,w] -> [T,C]
            batch_sum, batch_square = z.sum(axes), z.square().sum(axes)
            sums = batch_sum if sums is None else sums + batch_sum
            squares = batch_square if squares is None else squares + batch_square
            count += z.shape[0] * z.shape[3] * z.shape[4]
        if not count:
            raise ValueError("Cannot calibrate FlowCast on an empty training set")
        mean = sums / count
        std = (squares / count - mean.square()).clamp_min(0).sqrt().mean()
        if not torch.isfinite(mean).all() or not torch.isfinite(std) or std <= 0:
            raise ValueError("FlowCast training latents have nonfinite moments or zero variance")
        self.latent_mean.copy_(mean.mean())
        self.latent_std.copy_(std)
        self.stats_fitted.fill_(True)

    def encode(self, pixels):
        z = self.codec.model.encode(pixels).movedim(2, -1).float()
        if z.device != self.latent_mean.device:
            z = z.to(self.latent_mean.device, non_blocking=True)
        return (z - self.latent_mean) / self.latent_std

    def encode_history(self, history):
        return self.encode(history[:, :, self.target_slice])

    def training_loss(self, history, target, generator=None, *, history_latent=None):
        latent = self.encode_history(history) if history_latent is None else history_latent
        observed = self.field.pack_history(latent, history)
        future = self.encode(target)
        noise = torch.randn(future.shape, device=future.device, dtype=future.dtype, generator=generator)
        time = torch.rand(future.shape[0], device=future.device, generator=generator)
        state = torch.lerp(noise, future, time[:, None, None, None, None])
        if self.sigma:
            jitter = torch.randn(future.shape, device=future.device, dtype=future.dtype, generator=generator)
            state = state + self.sigma * jitter
        velocity = self.field(state, time, observed)
        return F.mse_loss(velocity.float(), future - noise)

    def _sample_block(self, history, steps, generator):
        b, _, h, w, _ = history.shape
        shape = (b, self.block_frames, h, w, self.ema.channels)
        state = torch.randn(shape, dtype=history.dtype, device=history.device, generator=generator)
        for step in range(steps):
            time = state.new_full((b,), step / steps)
            state = state + self.ema(state, time, history) / steps
        if self.ema.aux_projection is not None:
            # Future covariates are unknown. Persist the last observed covariates
            # only for subsequent forecast blocks; never consume future labels.
            auxiliary = history[:, -1:, ..., self.ema.channels:].expand_as(state)
            state = torch.cat((state, auxiliary), dim=-1)
        return state

    @torch.no_grad()
    def sample_ensemble(self, history, frames, members, steps, generator=None, *, history_latent=None):
        if steps < 1:
            raise ValueError("FlowCast Euler sampling requires at least one step")
        latent = self.encode_history(history) if history_latent is None else history_latent
        observed = self.ema.pack_history(latent, history)
        samples = rollout_ensemble(observed, self._sample_block, history_frames=self.history_frames,
                                   block_frames=self.block_frames, frames=frames, members=members,
                                   steps=steps, generator=generator)
        # [B,M,T,h,w,C] -> [B,M,T,C,h,w]. Decode each member before taking a mean.
        latent = samples[..., :self.ema.channels].movedim(-1, -3)
        decoded = self.codec.model.decode(latent * self.latent_std + self.latent_mean)
        if decoded.device != history.device:
            decoded = decoded.to(history.device, non_blocking=True)
        return decoded
