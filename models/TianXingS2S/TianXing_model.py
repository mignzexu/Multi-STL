"""TianXing-S2S codecs, published coupled denoiser and daily UniPC rollout."""

import torch
from diffusers import UniPCMultistepScheduler, VQModel
from torch import nn
from torch.nn import functional as F

from models.ensemble import latitude_weights

from .schema import ATMOSPHERE_LATENTS, BOUNDARY_LATENTS, FIELD_NAMES, GROUPS, LATENT_NAMES, PUBLISHED_FIELDS
from .upstream.diffusion_model import Diffusion_Model


class CodecBank(nn.Module):
    compression = 4

    def __init__(self, configs):
        super().__init__()
        cfg = configs
        widths = tuple(cfg.tianxing_codec_widths)
        groups = cfg.tianxing_codec_groups
        if len(widths) != 3 or groups < 1 or any(width < groups or width % groups for width in widths):
            raise ValueError("TianXing-S2S needs three codec widths divisible by the normalization groups")
        if cfg.tianxing_codec_layers < 1 or cfg.tianxing_codebook_size < 2:
            raise ValueError("TianXing-S2S needs positive codec depth and at least two codebook entries")
        if any(size < self.compression or size % self.compression for size in cfg.img_size):
            raise ValueError("TianXing-S2S fields must be divisible by the fourfold VQ compression")
        self.codecs = nn.ModuleDict({
            name: VQModel(
                in_channels=len(fields), out_channels=len(fields), latent_channels=width, vq_embed_dim=width,
                down_block_types=("DownEncoderBlock2D", "AttnDownEncoderBlock2D", "AttnDownEncoderBlock2D"),
                up_block_types=("AttnUpDecoderBlock2D", "AttnUpDecoderBlock2D", "UpDecoderBlock2D"),
                block_out_channels=widths, layers_per_block=cfg.tianxing_codec_layers,
                num_vq_embeddings=cfg.tianxing_codebook_size, norm_num_groups=groups,
            ) for name, fields, width in GROUPS
        })

    def encode(self, frames):
        fields = frames.flatten(0, 1).split([len(names) for _, names, _ in GROUPS], dim=1)
        latent = [self.codecs[name].encode(group).latents for (name, _, _), group in zip(GROUPS, fields)]
        return torch.cat(latent, dim=1).unflatten(0, frames.shape[:2])

    def decode(self, latent, *, published_only=False):
        fields = []
        offset = 0
        for name, _, width in GROUPS:
            if published_only and offset >= ATMOSPHERE_LATENTS:
                break
            group = latent[:, :, offset:offset + width].flatten(0, 1)
            decoded = [self.codecs[name].decode(part).sample for part in group.split(5)]
            fields.append(torch.cat(decoded, dim=0))
            offset += width
        return torch.cat(fields, dim=1).unflatten(0, latent.shape[:2])

    def reconstruction_loss(self, frames):
        fields = frames.flatten(0, 1).split([len(names) for _, names, _ in GROUPS], dim=1)
        reconstructed, losses = [], []
        weights = latitude_weights(frames)
        for (name, _, _), group in zip(GROUPS, fields):
            output = self.codecs[name](group)
            reconstructed.append(output.sample)
            error = (output.sample.float() - group).square()
            rmse = (error * weights).mean().clamp_min(1e-12).sqrt()
            losses.append(rmse + output.commit_loss)
        return torch.stack(losses).mean(), torch.cat(reconstructed, dim=1).unflatten(0, frames.shape[:2])

    def forward(self, frames):
        return self.decode(self.encode(frames))


class DailyDiffusion(nn.Module):
    latent_scale = 0.18215
    frame_hours = 24

    def __init__(self, configs, codec=None):
        super().__init__()
        cfg = configs
        self.codec = codec
        self.timesteps = cfg.tianxing_timesteps
        if self.timesteps < 2:
            raise ValueError("TianXing-S2S requires at least two training noise levels")
        factor = CodecBank.compression if codec is not None else 1
        self.grid = tuple(size // factor for size in cfg.img_size)
        if min(self.grid) < 1 or cfg.tianxing_heads < 1 or cfg.tianxing_head_dim < 2:
            raise ValueError("Invalid TianXing-S2S latent grid or attention dimensions")
        depths = (cfg.tianxing_interaction_layers, cfg.tianxing_encoder_layers, cfg.tianxing_decoder_layers)
        if min(depths) < 1:
            raise ValueError("TianXing-S2S needs positive interaction, encoder and decoder depths")
        self.denoiser = Diffusion_Model(
            in_channels_atm=3 * ATMOSPHERE_LATENTS, in_channels_bound=3 * BOUNDARY_LATENTS,
            out_channels=len(LATENT_NAMES), num_attention_heads=cfg.tianxing_heads,
            attention_head_dim=cfg.tianxing_head_dim, num_layers=depths[0],
            num_layers_encoder=depths[1], num_layers_decoder=depths[2],
            sample_size=self.grid, patch_size=(1, 1),
        )
        self.denoiser.gradient_checkpointing = cfg.tianxing_checkpoint_blocks
        self.register_buffer("alphas", self.scheduler().alphas_cumprod)

    def scheduler(self):
        return UniPCMultistepScheduler(
            num_train_timesteps=self.timesteps, beta_start=0.0001, beta_end=0.02, beta_schedule="linear",
            solver_order=2, solver_type="bh2", prediction_type="epsilon", thresholding=False,
            lower_order_final=True, predict_x0=True, use_karras_sigmas=False, timestep_spacing="linspace",
        )

    @staticmethod
    def _days(history, calendar, frames):
        if (calendar.ndim != 3 or calendar.shape[0] != history.shape[0] or calendar.shape[2] != 2
                or calendar.shape[1] < frames + 2):
            raise ValueError("TianXing-S2S needs [B,T,2] calendar data covering history and forecast dates")
        days = calendar[:, 2:frames + 2, 0].to(history.device).float()
        if not ((days >= 0) & (days <= 1)).all():
            raise ValueError("TianXing-S2S first calendar feature must be a year fraction in [0,1]")
        return days * 365

    @torch.no_grad()
    def _encode(self, frames):
        if frames.ndim != 5:
            raise ValueError("TianXing-S2S states must have shape [B,T,C,H,W]")
        channels = len(LATENT_NAMES) if self.codec is None else len(FIELD_NAMES)
        if frames.shape[2] != channels:
            raise ValueError(f"TianXing-S2S expects {channels} channels in the selected input space")
        latent = frames if self.codec is None else self.codec.model.encode(frames)
        if tuple(latent.shape[-2:]) != self.grid:
            raise ValueError("TianXing-S2S input does not match the configured latent grid")
        return latent.float() / self.latent_scale

    def _epsilon(self, history, noisy, day, timestep):
        states = torch.cat((history.flatten(1, 2), noisy), dim=1)
        return self.denoiser(states, day, timestep, return_dict=False)[0].float()

    def training_loss(self, history, calendar, target, generator=None):
        if history.shape[1] != 2 or target.shape[1] != 1:
            raise ValueError("TianXing-S2S trains on two history days and one future day")
        day = self._days(history, calendar, 1)[:, 0]
        condition, target = self._encode(history), self._encode(target)[:, 0]
        options = {"device": target.device, "generator": generator}
        timestep = torch.randint(self.timesteps, (target.shape[0],), **options)
        alpha = self.alphas[timestep].view(-1, 1, 1, 1)
        noise = torch.randn(target.shape, **options)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        return F.mse_loss(self._epsilon(condition, noisy, day, timestep), noise)

    @torch.no_grad()
    def _sample_day(self, history, day, steps, generator):
        scheduler = self.scheduler()
        scheduler.set_timesteps(steps, device=history.device)
        state = torch.randn(history[:, 0].shape, device=history.device, generator=generator) * scheduler.init_noise_sigma
        for timestep in scheduler.timesteps:
            inputs = scheduler.scale_model_input(state, timestep)
            prediction = self._epsilon(history, inputs, day, timestep.expand(history.shape[0]))
            state = scheduler.step(prediction, timestep, state, return_dict=False)[0]
        return state.unsqueeze(1)

    @torch.no_grad()
    def sample_ensemble(self, history, calendar, frames, members, steps, generator=None):
        if history.shape[1] != 2 or min(frames, members) < 1 or not 1 <= steps < self.timesteps:
            raise ValueError("TianXing-S2S needs two history days, positive members and steps below the training levels")
        days = self._days(history, calendar, frames).unbind(1)
        encoded = self._encode(history)
        forecasts = []
        for _ in range(members):
            condition = encoded
            future = []
            for day in days:
                state = self._sample_day(condition, day, steps, generator)
                future.append(state)
                condition = torch.cat((condition[:, 1:], state), dim=1)
            latent = torch.cat(future, dim=1) * self.latent_scale
            forecast = latent if self.codec is None else self.codec.model.decode(latent, published_only=True)
            forecasts.append(forecast)
        return torch.stack(forecasts, dim=1)


if __name__ == "__main__":
    from argparse import Namespace

    from .config import TianXing_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    codec_options = TianXing_Config(None, "Stage1").model_config
    codec_options.update(img_size=[16, 24], tianxing_codec_widths=[8, 8, 8],
                         tianxing_codec_layers=1, tianxing_codec_groups=4, tianxing_codebook_size=8)
    codec = nn.ModuleDict({"model": CodecBank(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = TianXing_Config(None, "Stage2").model_config
    options.update(img_size=[16, 24], tianxing_heads=2, tianxing_head_dim=8, tianxing_interaction_layers=1,
                   tianxing_encoder_layers=1, tianxing_decoder_layers=1, tianxing_timesteps=8)
    model = DailyDiffusion(Namespace(**options), codec).eval()
    history = torch.randn(1, 2, len(FIELD_NAMES), 16, 24)
    calendar = torch.tensor([[[0.1, 0.0], [0.11, 0.0], [0.12, 0.0]]])
    output = model.sample_ensemble(history, calendar, frames=1, members=1, steps=2, generator=generator)
    assert output.shape == (1, 1, 1, 71, 16, 24), output.shape
    assert torch.isfinite(output).all()
    print(f"TianXing-S2S native field forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
