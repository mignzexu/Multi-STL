"""Spherical DCAE compression and Latent EDM 3D Transformer forecasting for LaDCast."""

from copy import deepcopy
import math

from diffusers import EDMDPMSolverMultistepScheduler
import torch
from torch import nn

from .upstream.DCAE import AutoencoderDC
from .upstream.LaDCast_3D_model import LaDCastTransformer3DModel
from .utils import (
    latitude_weights,
    resolve_static_channels,
    rollout_ensemble,
    sample_karras_sigma_indices,
    step_ema,
)


class SphericalCodec(nn.Module):
    """Spherical-convolution Deep Compression Autoencoder (DCAE) with optional EMA shadow weights."""

    def __init__(self, configs):
        super().__init__()
        cfg = configs
        self.static_variables = resolve_static_channels(cfg)
        self.out_slice = slice(*cfg.label_idx)
        widths = tuple(cfg.ladcast_codec_widths)
        layers = tuple(cfg.ladcast_codec_layers)
        head = int(cfg.ladcast_codec_head)
        if len(widths) < 2 or len(layers) != len(widths) or min(layers) < 1 or head < 1:
            raise ValueError("LaDCast needs matching codec widths and positive layer depths")

        raw_blocks = getattr(cfg, "ladcast_codec_block_types", None)
        if raw_blocks is None:
            n_res = min(2, len(widths) - 1)
            blocks = ("ResBlock",) * n_res + ("EfficientViTBlock",) * (len(widths) - n_res)
        else:
            blocks = tuple(raw_blocks)
            if len(blocks) != len(widths):
                raise ValueError("ladcast_codec_block_types must match ladcast_codec_widths length")

        for block_type, width in zip(blocks, widths):
            if block_type == "EfficientViTBlock" and width < head:
                raise ValueError("LaDCast EfficientViTBlock widths must be >= ladcast_codec_head")

        raw_scales = getattr(cfg, "ladcast_codec_qkv_multiscales", None)
        if raw_scales is None:
            scales = tuple(() if b == "ResBlock" else (5,) for b in blocks)
        else:
            scales = tuple(tuple(s) for s in raw_scales)
            if len(scales) != len(widths):
                raise ValueError("ladcast_codec_qkv_multiscales must match ladcast_codec_widths length")

        factor = 2 ** (len(widths) - 1)
        self.grid = tuple(cfg.img_size)
        if any(size < factor or size % factor for size in self.grid):
            raise ValueError(f"LaDCast grid {self.grid} must be divisible by codec compression factor {factor}")
        self.latent_grid = tuple(size // factor for size in self.grid)
        self.latent_channels = int(cfg.ladcast_latent_channels)
        if self.latent_channels < 1:
            raise ValueError("LaDCast requires at least one latent channel")

        self.chunk_size = int(getattr(cfg, "ladcast_codec_chunk", 8))
        if self.chunk_size < 1:
            raise ValueError("ladcast_codec_chunk must be positive")

        self.channels = len(cfg.in_category)
        self.net = AutoencoderDC(
            in_channels=self.channels,
            out_channels=self.channels,
            latent_channels=self.latent_channels,
            attention_head_dim=head,
            encoder_block_types=blocks,
            decoder_block_types=blocks,
            encoder_block_out_channels=widths,
            decoder_block_out_channels=widths,
            encoder_layers_per_block=layers,
            decoder_layers_per_block=layers,
            encoder_qkv_multiscales=scales,
            decoder_qkv_multiscales=scales,
            static_channels=len(self.static_variables),
        )

        self.use_ema = bool(getattr(cfg, "ladcast_use_ema", True))
        self.ema_decay = float(getattr(cfg, "ladcast_ema_decay", 0.9999))
        self.ema_inv_gamma = float(getattr(cfg, "ladcast_ema_inv_gamma", 1.0))
        self.ema_power = float(getattr(cfg, "ladcast_ema_power", 0.66667))
        self.ema_update_after_step = int(getattr(cfg, "ladcast_ema_update_after_step", 1000))
        self.ema = deepcopy(self.net).requires_grad_(False).eval() if self.use_ema else None
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))

    def train(self, mode=True):
        super().train(mode)
        if self.ema is not None:
            self.ema.eval()
        return self

    @torch.no_grad()
    def update_ema(self):
        if self.ema is None:
            return 0.0
        return step_ema(
            self.net,
            self.ema,
            self.ema_step,
            max_decay=self.ema_decay,
            inv_gamma=self.ema_inv_gamma,
            power=self.ema_power,
            update_after_step=self.ema_update_after_step,
        )

    def _active_net(self, use_ema=None):
        if use_ema is None:
            use_ema = self.ema is not None and not self.training
        return self.ema if (use_ema and self.ema is not None) else self.net

    def encode(self, frames, *, use_ema=None):
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (self.channels, *self.grid):
            raise ValueError("LaDCast DCAE expects [B,T,C,H,W] on its training grid")
        net = self._active_net(use_ema)
        flat = frames.flatten(0, 1)
        if not torch.is_grad_enabled() and flat.shape[0] > self.chunk_size:
            parts = [net.encode(part, return_dict=False)[0] for part in flat.split(self.chunk_size)]
            latent = torch.cat(parts, dim=0)
        else:
            latent = net.encode(flat, return_dict=False)[0]
        if latent.device != frames.device:
            latent = latent.to(frames.device, non_blocking=True)
        return latent.unflatten(0, frames.shape[:2])

    def decode(self, latent, *, use_ema=None):
        net = self._active_net(use_ema)
        flat = latent.flatten(0, 1)
        if not torch.is_grad_enabled() and flat.shape[0] > self.chunk_size:
            parts = [net.decode(part, return_static=True, return_dict=False)[0] for part in flat.split(self.chunk_size)]
            fields = torch.cat(parts, dim=0)
        else:
            fields = net.decode(flat, return_static=True, return_dict=False)[0]
        if fields.device != latent.device:
            fields = fields.to(latent.device, non_blocking=True)
        return fields.unflatten(0, latent.shape[:2])

    def forward(self, frames, *, use_ema=None):
        return self.decode(self.encode(frames, use_ema=use_ema), use_ema=use_ema)


class LatentEDM(nn.Module):
    """LaDCast 3D Transformer latent EDM diffusion forecaster with channel-wise latent normalization & EMA."""

    def __init__(self, codec, configs):
        super().__init__()
        cfg = configs
        resolve_static_channels(cfg)
        self.codec = codec
        self.history, self.forecast = cfg.total_seq
        self.frame_hours = int(getattr(cfg, "data_stride", 1))
        self.out_slice = slice(*cfg.label_idx)
        self.channels = len(cfg.out_category)

        self.auto_latent_norm = bool(getattr(cfg, "ladcast_auto_latent_norm", True))
        self.scale = float(getattr(cfg, "ladcast_latent_scale", 1.0))
        self.sigma_data = float(cfg.ladcast_sigma_data)
        sigma_min, sigma_max = float(cfg.ladcast_sigma_min), float(cfg.ladcast_sigma_max)
        if not all(math.isfinite(v) and v > 0 for v in (self.scale, self.sigma_data, sigma_min, sigma_max)):
            raise ValueError("LaDCast latent and EDM noise scales must be finite and positive")
        if sigma_min >= sigma_max or self.frame_hours < 1:
            raise ValueError("LaDCast requires sigma_min < sigma_max and a positive time stride")

        self.p_mean = float(getattr(cfg, "ladcast_p_mean", -1.2))
        self.p_std = float(getattr(cfg, "ladcast_p_std", 1.2))
        self.lat_weighted_loss = bool(getattr(cfg, "ladcast_lat_weighted_loss", True))
        self.default_sampler = str(getattr(cfg, "ladcast_sampler", "edm")).lower()
        if self.default_sampler not in ("edm", "dpm"):
            raise ValueError("ladcast_sampler must be 'edm' (2nd-order Heun) or 'dpm' (EDMDPMSolverMultistep)")
        self.s_churn = float(getattr(cfg, "ladcast_s_churn", 0.0))
        self.s_noise = float(getattr(cfg, "ladcast_s_noise", 1.0))

        self.scheduler_options = {
            "num_train_timesteps": 1000,
            "sigma_data": self.sigma_data,
            "sigma_min": sigma_min,
            "sigma_max": sigma_max,
        }
        self.training_scheduler = EDMDPMSolverMultistepScheduler(**self.scheduler_options)

        lat, lon = codec.model.latent_grid
        half_lat, half_lon = 90.0 / lat, 180.0 / lon
        start_pos = tuple(getattr(cfg, "ladcast_rope_start_pos", (-90.0 + half_lat, half_lon)))
        end_pos = tuple(getattr(cfg, "ladcast_rope_end_pos", (90.0 - half_lat, 360.0 - half_lon)))
        dimensions = tuple(cfg.ladcast_rope_dims)
        if len(dimensions) != 3 or any(value < 2 or value % 2 for value in dimensions):
            raise ValueError("LaDCast GeoRoPE requires three positive even axis dimensions")
        if (
            cfg.ladcast_heads < 1
            or min(cfg.ladcast_joint_layers, cfg.ladcast_single_layers, cfg.ladcast_refiner_layers) < 1
        ):
            raise ValueError("LaDCast requires positive head and layer counts")

        latent_channels = codec.model.latent_channels
        self.denoiser = LaDCastTransformer3DModel(
            in_channels=latent_channels,
            out_channels=latent_channels,
            num_attention_heads=cfg.ladcast_heads,
            attention_head_dim=sum(dimensions),
            num_layers=cfg.ladcast_joint_layers,
            num_single_layers=cfg.ladcast_single_layers,
            num_refiner_layers=cfg.ladcast_refiner_layers,
            mlp_ratio=cfg.ladcast_mlp_ratio,
            qk_norm="rms_norm",
            rope_theta=float(getattr(cfg, "ladcast_rope_theta", 256.0)),
            rope_axes_dim=dimensions,
            conditioning_tensor_in_channels=latent_channels,
            conditioning_tensor_rope_axes_dim=dimensions,
            rope_spatial_grid_start_pos=start_pos,
            rope_spatial_grid_end_pos=end_pos,
            spatial_deg2rad=True,
            incl_time_elapsed=bool(getattr(cfg, "ladcast_incl_time_elapsed", True)),
        )

        self.use_ema = bool(getattr(cfg, "ladcast_use_ema", True))
        self.ema_decay = float(getattr(cfg, "ladcast_ema_decay", 0.9999))
        self.ema_inv_gamma = float(getattr(cfg, "ladcast_ema_inv_gamma", 1.0))
        self.ema_power = float(getattr(cfg, "ladcast_ema_power", 0.6666667))
        self.ema_update_after_step = int(getattr(cfg, "ladcast_ema_update_after_step", 1000))
        self.ema = deepcopy(self.denoiser).requires_grad_(False).eval() if self.use_ema else None
        self.register_buffer("ema_step", torch.tensor(0, dtype=torch.long))

        # Per-channel latent normalization targeting std = sigma_data (0.5), matching upstream train_AR.py.
        self.register_buffer("latent_mean", torch.zeros(1, 1, latent_channels, 1, 1))
        self.register_buffer("latent_std", torch.ones(1, 1, latent_channels, 1, 1))
        self.register_buffer("stats_fitted", torch.tensor(False))

    def train(self, mode=True):
        super().train(mode)
        if self.ema is not None:
            self.ema.eval()
        return self

    @torch.no_grad()
    def update_ema(self):
        if self.ema is None:
            return 0.0
        return step_ema(
            self.denoiser,
            self.ema,
            self.ema_step,
            max_decay=self.ema_decay,
            inv_gamma=self.ema_inv_gamma,
            power=self.ema_power,
            update_after_step=self.ema_update_after_step,
        )

    @torch.no_grad()
    def fit_latent_stats(self, histories):
        """Estimate per-channel latent mean and std from training histories via the frozen DCAE."""
        sums = squares = None
        count = 0
        for history in histories:
            z = self.codec.model.encode(history).double()  # [B, T, C, h, w]
            axes = (0, 1, 3, 4)
            b_sum = z.sum(axes)
            b_sq = z.square().sum(axes)
            sums = b_sum if sums is None else sums + b_sum
            squares = b_sq if squares is None else squares + b_sq
            count += z.shape[0] * z.shape[1] * z.shape[3] * z.shape[4]
        if not count:
            raise ValueError("Cannot calibrate LaDCast latent statistics on an empty training set")
        mean = sums / count
        var = (squares / count - mean.square()).clamp_min(0.0)
        std = var.sqrt().clamp_min(1e-6)
        if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
            raise ValueError("LaDCast training latents produced non-finite statistics")
        self.latent_mean.copy_(mean.view(1, 1, -1, 1, 1).to(self.latent_mean.dtype))
        self.latent_std.copy_(std.view(1, 1, -1, 1, 1).to(self.latent_std.dtype))
        self.stats_fitted.fill_(True)

    def _to_edm_latent(self, z):
        if z.device != self.latent_mean.device:
            z = z.to(self.latent_mean.device, non_blocking=True)
        if self.auto_latent_norm and bool(self.stats_fitted.item()):
            return (z - self.latent_mean) / self.latent_std * self.sigma_data
        return z * self.scale

    def _from_edm_latent(self, z):
        if z.device != self.latent_mean.device:
            z = z.to(self.latent_mean.device, non_blocking=True)
        if self.auto_latent_norm and bool(self.stats_fitted.item()):
            return z / self.sigma_data * self.latent_std + self.latent_mean
        return z / self.scale

    def _active_denoiser(self, use_ema=None):
        if use_ema is None:
            use_ema = self.ema is not None and not self.training
        return self.ema if (use_ema and self.ema is not None) else self.denoiser

    def _estimate(self, noisy, time, history, *, timestamps=None, use_ema=None):
        net = self._active_denoiser(use_ema)
        output = net(
            noisy.movedim(1, 2),
            time,
            history.movedim(1, 2),
            time_elapsed=timestamps,
            return_dict=False,
        )[0]
        out = output.movedim(1, 2).float()
        return out if out.device == noisy.device else out.to(noisy.device, non_blocking=True)

    def training_loss(self, history, target, generator=None, *, timestamps=None):
        if (history.shape[1], target.shape[1]) != (self.history, self.forecast):
            raise ValueError("LaDCast training needs the configured history and forecast windows")
        with torch.no_grad():
            condition = self._to_edm_latent(self.codec.model.encode(history).float())
            clean = self._to_edm_latent(self.codec.model.encode(target).float())
        batch = clean.shape[0]
        scheduler = self.training_scheduler
        options = {"device": clean.device, "generator": generator}
        indices = sample_karras_sigma_indices(
            scheduler.sigmas,
            batch,
            p_mean=self.p_mean,
            p_std=self.p_std,
            generator=generator,
            device=clean.device,
        )
        time = scheduler.timesteps.to(clean.device)[indices]
        sigma = scheduler.sigmas.to(device=clean.device, dtype=clean.dtype)[indices].view(batch, 1, 1, 1, 1)
        noise = torch.randn(clean.shape, **options)
        noisy = clean + sigma * noise
        prediction = self._estimate(
            scheduler.precondition_inputs(noisy, sigma),
            time,
            condition,
            timestamps=timestamps,
            use_ema=False,
        )
        estimate = scheduler.precondition_outputs(noisy, prediction, sigma)
        weights = (sigma.square() + self.sigma_data ** 2) / (sigma * self.sigma_data).square()
        sq_error = (estimate - clean).square() * weights
        if self.lat_weighted_loss:
            sq_error = sq_error * latitude_weights(clean)
        return sq_error.mean()

    @torch.no_grad()
    def _sample_block_edm(self, history, steps, generator=None, *, timestamps=None, use_ema=None):
        """Upstream Karras 2nd-order Heun EDM sampler (origin/ladcast/ladcast/pipelines/edm_sampler.py)."""
        scheduler = EDMDPMSolverMultistepScheduler(**self.scheduler_options)
        scheduler.set_timesteps(steps, device=history.device)
        t_steps = scheduler.sigmas.to(device=history.device, dtype=torch.float64)
        batch = history.shape[0]
        shape = (batch, self.forecast, *history.shape[2:])
        latents = torch.randn(shape, device=history.device, dtype=history.dtype, generator=generator)
        x_next = latents.to(torch.float64) * t_steps[0]

        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            x_cur = x_next
            if self.s_churn > 0:
                gamma = min(self.s_churn / steps, math.sqrt(2.0) - 1.0)
                t_hat = t_cur + gamma * t_cur
                eps = torch.randn(x_cur.shape, device=x_cur.device, dtype=x_cur.dtype, generator=generator)
                x_hat = x_cur + (t_hat * t_hat - t_cur * t_cur).sqrt() * self.s_noise * eps
            else:
                t_hat = t_cur
                x_hat = x_cur

            c_noise = scheduler.precondition_noise(t_hat).reshape(-1).expand(batch).to(torch.float32)
            model_in = scheduler.precondition_inputs(x_hat, t_hat).to(torch.float32)
            denoised = self._estimate(model_in, c_noise, history, timestamps=timestamps, use_ema=use_ema).to(torch.float64)
            denoised = scheduler.precondition_outputs(x_hat, denoised, t_hat)
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur

            if i < steps - 1:
                c_noise_next = scheduler.precondition_noise(t_next).reshape(-1).expand(batch).to(torch.float32)
                model_in_next = scheduler.precondition_inputs(x_next, t_next).to(torch.float32)
                denoised_next = self._estimate(
                    model_in_next, c_noise_next, history, timestamps=timestamps, use_ema=use_ema
                ).to(torch.float64)
                denoised_next = scheduler.precondition_outputs(x_next, denoised_next, t_next)
                d_prime = (x_next - denoised_next) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)

        return x_next.to(history.dtype)

    @torch.no_grad()
    def _sample_block_dpm(self, history, steps, generator=None, *, timestamps=None, use_ema=None):
        """Upstream EDMDPMSolverMultistepScheduler sampler (AutoRegressive2DPipeline)."""
        scheduler = EDMDPMSolverMultistepScheduler(**self.scheduler_options)
        scheduler.set_timesteps(steps, device=history.device)
        batch = history.shape[0]
        shape = (batch, self.forecast, *history.shape[2:])
        noisy = torch.randn(shape, device=history.device, dtype=history.dtype, generator=generator)
        noisy = noisy * scheduler.init_noise_sigma
        for timestep in scheduler.timesteps:
            model_input = scheduler.scale_model_input(noisy, timestep)
            estimate = self._estimate(
                model_input, timestep.expand(batch).to(history.device), history, timestamps=timestamps, use_ema=use_ema
            )
            noisy = scheduler.step(estimate, timestep, noisy, return_dict=False)[0]
        return noisy

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None, offset=0, *, timestamps=None, sampler=None, use_ema=None):
        del offset
        if not 1 <= steps <= self.training_scheduler.config.num_train_timesteps:
            raise ValueError("LaDCast sampling steps must be within the training schedule")
        mode = self.default_sampler if sampler is None else str(sampler).lower()
        if mode == "edm":
            return self._sample_block_edm(history, steps, generator, timestamps=timestamps, use_ema=use_ema)
        if mode == "dpm":
            return self._sample_block_dpm(history, steps, generator, timestamps=timestamps, use_ema=use_ema)
        raise ValueError(f"Unsupported LaDCast sampler {mode!r}; expected 'edm' or 'dpm'")

    @torch.no_grad()
    def sample_ensemble(
        self, history, frames, members, steps, generator=None, *, timestamps=None, sampler=None, use_ema=None
    ):
        condition = self._to_edm_latent(self.codec.model.encode(history).float())

        def _block_fn(hist, n_steps, gen, offset):
            return self.sample_block(
                hist, n_steps, gen, offset=offset, timestamps=timestamps, sampler=sampler, use_ema=use_ema
            )

        latent = rollout_ensemble(
            condition,
            _block_fn,
            history_frames=self.history,
            block_frames=self.forecast,
            frames=frames,
            members=members,
            steps=steps,
            generator=generator,
        )
        # Decode member by member to keep peak codec memory independent of ensemble size.
        fields = [
            self.codec.model.decode(self._from_edm_latent(member))[:, :, self.out_slice]
            for member in latent.unbind(1)
        ]
        out = torch.stack(fields, dim=1)
        return out if out.device == history.device else out.to(history.device, non_blocking=True)


if __name__ == "__main__":
    from argparse import Namespace

    from .config import LaDCast_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    channels = ["t2m", "u10", "v10"]
    codec_options = LaDCast_Config("smoke", "Stage1").model_config
    codec_options.update(
        img_size=[32, 64],
        in_category=channels + ["orography", "lsm"],
        out_category=channels,
        label_idx=[0, 3],
        total_seq=[1, 2],
    )
    codec = nn.ModuleDict({"model": SphericalCodec(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = LaDCast_Config("smoke", "Stage2").model_config
    options.update(
        img_size=[32, 64],
        in_category=channels + ["orography", "lsm"],
        out_category=channels,
        label_idx=[0, 3],
        total_seq=[1, 2],
        data_stride=1,
    )
    model = LatentEDM(codec, Namespace(**options)).eval()
    history = torch.randn(1, 1, 5, 32, 64)
    output = model.sample_ensemble(history, frames=2, members=2, steps=2, generator=generator)
    assert output.shape == (1, 2, 2, 3, 32, 64), output.shape
    assert torch.isfinite(output).all()
    print(f"LaDCast DCAE and EDM ensemble: {tuple(history.shape)} -> {tuple(output.shape)}")
