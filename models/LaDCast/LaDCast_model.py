"""Spherical compression and EDM forecasting on Multi-STL WeatherBench tensors."""

import math

import torch
from diffusers import EDMDPMSolverMultistepScheduler
from torch import nn

from models.ensemble import latitude_weights, rollout_ensemble

from .upstream.DCAE import AutoencoderDC
from .upstream.LaDCast_3D_model import LaDCastTransformer3DModel


class SphericalCodec(nn.Module):
    def __init__(self, configs):
        super().__init__()
        cfg = configs
        widths = tuple(cfg.ladcast_codec_widths)
        layers = tuple(cfg.ladcast_codec_layers)
        head = cfg.ladcast_codec_head
        if len(widths) < 2 or len(layers) != len(widths) or min(layers) < 1 or head < 1:
            raise ValueError("LaDCast needs matching codec widths and positive layer depths")
        if any(width < head or width % head for width in widths):
            raise ValueError("LaDCast codec widths must be divisible by its attention head dimension")
        factor = 2 ** (len(widths) - 1)
        self.grid = tuple(cfg.img_size)
        if any(size < factor or size % factor for size in self.grid):
            raise ValueError("LaDCast grid must be divisible by the codec compression factor")
        self.latent_grid = tuple(size // factor for size in self.grid)
        self.latent_channels = cfg.ladcast_latent_channels
        if self.latent_channels < 1:
            raise ValueError("LaDCast requires at least one latent channel")
        self.channels = len(cfg.in_category)
        blocks = ("ResBlock",) + ("EfficientViTBlock",) * (len(widths) - 1)
        scales = ((),) + ((5,),) * (len(widths) - 1)
        self.net = AutoencoderDC(
            in_channels=self.channels, out_channels=self.channels, latent_channels=self.latent_channels,
            attention_head_dim=head,
            encoder_block_types=blocks, decoder_block_types=blocks,
            encoder_block_out_channels=widths, decoder_block_out_channels=widths,
            encoder_layers_per_block=layers, decoder_layers_per_block=layers,
            encoder_qkv_multiscales=scales, decoder_qkv_multiscales=scales,
            static_channels=len(cfg.ladcast_static_variables),
        )

    def encode(self, frames):
        if frames.ndim != 5 or tuple(frames.shape[2:]) != (self.channels, *self.grid):
            raise ValueError("LaDCast DCAE expects [B,T,C,H,W] on its training grid")
        latent = self.net.encode(frames.flatten(0, 1), return_dict=False)[0]
        return latent.unflatten(0, frames.shape[:2])

    def decode(self, latent):
        fields = self.net.decode(latent.flatten(0, 1), return_static=True, return_dict=False)[0]
        return fields.unflatten(0, latent.shape[:2])

    def forward(self, frames):
        return self.decode(self.encode(frames))


class LatentEDM(nn.Module):
    def __init__(self, codec, configs):
        super().__init__()
        cfg = configs
        self.codec = codec
        self.history, self.forecast = cfg.total_seq
        self.frame_hours = cfg.data_stride
        self.channels = len(cfg.out_category)
        self.scale = cfg.ladcast_latent_scale
        sigma_data, sigma_min, sigma_max = cfg.ladcast_sigma_data, cfg.ladcast_sigma_min, cfg.ladcast_sigma_max
        if not all(math.isfinite(value) and value > 0 for value in (self.scale, sigma_data, sigma_min, sigma_max)):
            raise ValueError("LaDCast latent and EDM noise scales must be finite and positive")
        if sigma_min >= sigma_max or self.frame_hours < 1:
            raise ValueError("LaDCast requires sigma_min < sigma_max and a positive time stride")
        self.scheduler_options = {"sigma_data": sigma_data, "sigma_min": sigma_min, "sigma_max": sigma_max}
        self.training_scheduler = EDMDPMSolverMultistepScheduler(**self.scheduler_options)

        lat, lon = codec.model.latent_grid
        half_lat, half_lon = 90 / lat, 180 / lon
        dimensions = tuple(cfg.ladcast_rope_dims)
        if len(dimensions) != 3 or any(value < 2 or value % 2 for value in dimensions):
            raise ValueError("LaDCast GeoRoPE requires three positive even axis dimensions")
        if cfg.ladcast_heads < 1 or min(cfg.ladcast_joint_layers, cfg.ladcast_single_layers, cfg.ladcast_refiner_layers) < 1:
            raise ValueError("LaDCast requires positive head and layer counts")
        channels = codec.model.latent_channels
        self.denoiser = LaDCastTransformer3DModel(
            in_channels=channels, out_channels=channels,
            num_attention_heads=cfg.ladcast_heads, attention_head_dim=sum(dimensions),
            num_layers=cfg.ladcast_joint_layers, num_single_layers=cfg.ladcast_single_layers,
            num_refiner_layers=cfg.ladcast_refiner_layers, mlp_ratio=cfg.ladcast_mlp_ratio,
            rope_axes_dim=dimensions, conditioning_tensor_in_channels=channels,
            conditioning_tensor_rope_axes_dim=dimensions,
            rope_spatial_grid_start_pos=(-90 + half_lat, half_lon),
            rope_spatial_grid_end_pos=(90 - half_lat, 360 - half_lon),
            spatial_deg2rad=True,
        )

    def _estimate(self, noisy, time, history):
        output = self.denoiser(
            noisy.movedim(1, 2), time, history.movedim(1, 2), return_dict=False,
        )[0]
        return output.movedim(1, 2).float()

    def training_loss(self, history, target, generator=None):
        if (history.shape[1], target.shape[1]) != (self.history, self.forecast):
            raise ValueError("LaDCast training needs the configured history and forecast windows")
        with torch.no_grad():
            condition = self.codec.model.encode(history).float() * self.scale
            clean = self.codec.model.encode(target).float() * self.scale
        batch = clean.shape[0]
        scheduler = self.training_scheduler
        options = {"device": clean.device, "generator": generator}
        sigma = (torch.randn((batch,), **options) * 1.2 - 1.2).exp()
        sigma = sigma.clamp(scheduler.config.sigma_min, scheduler.config.sigma_max)
        time = scheduler.precondition_noise(sigma)
        sigma = sigma.view(batch, 1, 1, 1, 1)
        noisy = clean + sigma * torch.randn(clean.shape, **options)
        prediction = self._estimate(scheduler.precondition_inputs(noisy, sigma), time, condition)
        estimate = scheduler.precondition_outputs(noisy, prediction, sigma)
        sigma_data = scheduler.config.sigma_data
        weights = (sigma.square() + sigma_data ** 2) / (sigma * sigma_data).square()
        return ((estimate - clean).square() * weights * latitude_weights(clean)).mean()

    @torch.no_grad()
    def sample_block(self, history, steps, generator=None):
        if not 1 <= steps <= self.training_scheduler.config.num_train_timesteps:
            raise ValueError("LaDCast sampling steps must be within the training schedule")
        scheduler = EDMDPMSolverMultistepScheduler(**self.scheduler_options)
        scheduler.set_timesteps(steps, device=history.device)
        shape = (history.shape[0], self.forecast, *history.shape[2:])
        noisy = torch.randn(shape, device=history.device, dtype=history.dtype, generator=generator)
        noisy = noisy * scheduler.init_noise_sigma
        for index, timestep in enumerate(scheduler.timesteps):
            sigma = scheduler.sigmas[index].to(noisy.device)
            model_input = scheduler.precondition_inputs(noisy, sigma)
            estimate = self._estimate(model_input, timestep.expand(shape[0]), history)
            noisy = scheduler.step(estimate, timestep, noisy, return_dict=False)[0]
        return noisy

    @torch.no_grad()
    def sample_ensemble(self, history, frames, members, steps, generator=None):
        condition = self.codec.model.encode(history).float() * self.scale
        latent = rollout_ensemble(
            condition, self.sample_block, history_frames=self.history, block_frames=self.forecast,
            frames=frames, members=members, steps=steps, generator=generator,
        )
        # Decode member by member to keep the codec's peak memory independent of ensemble size.
        fields = [self.codec.model.decode(member / self.scale)[:, :, :self.channels] for member in latent.unbind(1)]
        return torch.stack(fields, dim=1)


if __name__ == "__main__":
    from argparse import Namespace

    from .config import LaDCast_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    channels = ["t2m", "u10", "v10"]
    codec_options = LaDCast_Config(None, "Stage1").model_config
    codec_options.update(img_size=[16, 16], in_category=channels + ["orography", "lsm"],
                         ladcast_codec_widths=[8, 16, 16], ladcast_codec_layers=[1, 1, 1],
                         ladcast_codec_head=8, ladcast_latent_channels=4)
    codec = nn.ModuleDict({"model": SphericalCodec(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = LaDCast_Config(None, "Stage2").model_config
    options.update(img_size=[16, 16], total_seq=[1, 2], out_category=channels, data_stride=1,
                   ladcast_heads=2, ladcast_rope_dims=[4, 6, 6], ladcast_joint_layers=1,
                   ladcast_single_layers=1, ladcast_mlp_ratio=2)
    model = LatentEDM(codec, Namespace(**options)).eval()
    history = torch.randn(1, 1, 5, 16, 16)
    output = model.sample_ensemble(history, frames=2, members=2, steps=2, generator=generator)
    assert output.shape == (1, 2, 2, 3, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"LaDCast DCAE and EDM ensemble: {tuple(history.shape)} -> {tuple(output.shape)}")
