"""TianXing-S2S VQ codecs, coupled optimal-transport diffusion denoiser and UniPC rollout."""

import torch
from diffusers import UniPCMultistepScheduler, VQModel
from torch import nn
from torch.nn import functional as F

from .schema import FIELD_NAMES, LATENT_NAMES, resolve_channel_schema
from .upstream.diffusion_model import Diffusion_Model
from .utils import compute_weighted_rmse


class CodecBank(nn.Module):
    """Group-wise VQ-VAE bank supporting both native 81-channel S2S and adaptive dataset schemas."""

    compression = 4

    def __init__(self, configs):
        super().__init__()
        cfg = configs
        self.schema = resolve_channel_schema(cfg, stage="Stage1")
        widths = tuple(cfg.tianxing_codec_widths)
        groups = cfg.tianxing_codec_groups
        if len(widths) != 3 or groups < 1 or any(width < groups or width % groups for width in widths):
            raise ValueError("TianXing-S2S needs three codec widths divisible by the normalization groups")
        if cfg.tianxing_codec_layers < 1 or cfg.tianxing_codebook_size < 2:
            raise ValueError("TianXing-S2S needs positive codec depth and at least two codebook entries")
        if any(size < self.compression or size % self.compression for size in cfg.img_size):
            raise ValueError("TianXing-S2S fields must be divisible by the fourfold VQ compression")
        self.chunk_size = int(getattr(cfg, "tianxing_codec_decode_chunk", 5))
        if self.chunk_size < 1:
            raise ValueError("tianxing_codec_decode_chunk must be positive")

        self.group_names = tuple(name for name, _, _ in self.schema.groups)
        self.group_indices = tuple(indices for _, indices, _ in self.schema.groups)
        self.group_widths = tuple(width for _, _, width in self.schema.groups)
        self._name_to_idx = {name: idx for idx, name in enumerate(self.group_names)}

        self.codecs = nn.ModuleList(
            [
                VQModel(
                    in_channels=len(indices),
                    out_channels=len(indices),
                    latent_channels=width,
                    vq_embed_dim=width,
                    down_block_types=("DownEncoderBlock2D", "AttnDownEncoderBlock2D", "AttnDownEncoderBlock2D"),
                    up_block_types=("AttnUpDecoderBlock2D", "AttnUpDecoderBlock2D", "UpDecoderBlock2D"),
                    block_out_channels=widths,
                    layers_per_block=cfg.tianxing_codec_layers,
                    num_vq_embeddings=cfg.tianxing_codebook_size,
                    norm_num_groups=groups,
                )
                for _, indices, width in self.schema.groups
            ]
        )

    def codec_by_name(self, name):
        return self.codecs[self._name_to_idx[name]]

    def _encode_group(self, codec, group, target_device):
        chunks = [codec.encode(part).latents for part in group.split(self.chunk_size)]
        out = torch.cat(chunks, dim=0)
        return out if out.device == target_device else out.to(target_device, non_blocking=True)

    def _decode_group(self, codec, group, target_device):
        chunks = [codec.decode(part).sample for part in group.split(self.chunk_size)]
        out = torch.cat(chunks, dim=0)
        return out if out.device == target_device else out.to(target_device, non_blocking=True)

    def encode(self, frames):
        flat = frames.flatten(0, 1)
        latents = [
            self._encode_group(codec, flat[:, list(indices)], frames.device)
            for codec, indices in zip(self.codecs, self.group_indices)
        ]
        return torch.cat(latents, dim=1).unflatten(0, frames.shape[:2])

    def decode(self, latent, *, published_only=False, out_indices=None):
        flat = latent.flatten(0, 1)
        batch_frames = flat.shape[0]
        target_indices = self.schema.out_indices if out_indices is None else tuple(out_indices)
        target_set = set(target_indices)

        decoded_by_channel = {}
        offset = 0
        for group_idx, (codec, indices, width) in enumerate(
            zip(self.codecs, self.group_indices, self.group_widths)
        ):
            group_latent = flat[:, offset:offset + width]
            offset += width
            if published_only:
                if self.schema.mode == "native_fields" and group_idx >= self.schema.published_group_count:
                    continue
                if self.schema.mode == "adaptive" and target_set.isdisjoint(indices):
                    continue
            decoded = self._decode_group(codec, group_latent, latent.device)
            for local_i, global_ch in enumerate(indices):
                decoded_by_channel[global_ch] = decoded[:, local_i:local_i + 1]

        if published_only:
            ordered_indices = (
                tuple(range(sum(len(idx) for idx in self.group_indices[:self.schema.published_group_count])))
                if self.schema.mode == "native_fields" and out_indices is None
                else target_indices
            )
        else:
            ordered_indices = tuple(range(self.schema.in_channels))

        if len(decoded_by_channel) == len(ordered_indices) and list(decoded_by_channel) == list(ordered_indices):
            merged = torch.cat(list(decoded_by_channel.values()), dim=1)
        else:
            merged = torch.cat([decoded_by_channel[ch] for ch in ordered_indices], dim=1)
        return merged.reshape(latent.shape[0], latent.shape[1], len(ordered_indices), *merged.shape[-2:])

    def reconstruction_loss(self, frames):
        flat = frames.flatten(0, 1)
        reconstructed_by_channel = {}
        losses = []

        for codec, indices in zip(self.codecs, self.group_indices):
            group = flat[:, list(indices)]
            if not torch.is_grad_enabled() and group.shape[0] > self.chunk_size:
                samples = []
                commit_weighted = None
                total = 0
                for part in group.split(self.chunk_size):
                    out = codec(part)
                    sample = out.sample
                    commit = out.commit_loss
                    if sample.device != frames.device:
                        sample = sample.to(frames.device, non_blocking=True)
                    if commit.device != frames.device:
                        commit = commit.to(frames.device, non_blocking=True)
                    samples.append(sample)
                    n = part.shape[0]
                    commit_weighted = commit * n if commit_weighted is None else commit_weighted + commit * n
                    total += n
                sample = torch.cat(samples, dim=0)
                commit_loss = commit_weighted / total
            else:
                out = codec(group)
                sample = out.sample
                commit_loss = out.commit_loss
                if sample.device != frames.device:
                    sample = sample.to(frames.device, non_blocking=True)
                if commit_loss.device != frames.device:
                    commit_loss = commit_loss.to(frames.device, non_blocking=True)

            rmse = compute_weighted_rmse(sample, group)
            losses.append(rmse + commit_loss)
            for local_i, global_ch in enumerate(indices):
                reconstructed_by_channel[global_ch] = sample[:, local_i:local_i + 1]

        reconstructed = torch.cat([reconstructed_by_channel[ch] for ch in range(self.schema.in_channels)], dim=1)
        return torch.stack(losses).mean(), reconstructed.unflatten(0, frames.shape[:2])

    def forward(self, frames):
        return self.decode(self.encode(frames), published_only=False)


class DailyDiffusion(nn.Module):
    latent_scale = 0.18215
    frame_hours = 24

    def __init__(self, configs, codec=None):
        super().__init__()
        cfg = configs
        self.codec = codec
        self.schema = resolve_channel_schema(cfg, stage="Stage2")
        if codec is not None:
            codec_schema = codec.model.schema
            if (
                codec_schema.atm_latents != self.schema.atm_latents
                or codec_schema.bound_latents != self.schema.bound_latents
            ):
                raise ValueError("TianXing-S2S Stage1 codec and Stage2 denoiser disagree on latent stream widths")

        self.timesteps = cfg.tianxing_timesteps
        if self.timesteps < 2:
            raise ValueError("TianXing-S2S requires at least two training noise levels")

        self.train_timecode_mode = getattr(cfg, "tianxing_train_timecode_mode", "target_day")
        if self.train_timecode_mode not in ("target_day", "window_start"):
            raise ValueError("tianxing_train_timecode_mode must be 'target_day' or 'window_start'")

        factor = CodecBank.compression if codec is not None else 1
        self.grid = tuple(size // factor for size in cfg.img_size)
        if min(self.grid) < 1 or cfg.tianxing_heads < 1 or cfg.tianxing_head_dim < 2:
            raise ValueError("Invalid TianXing-S2S latent grid or attention dimensions")
        depths = (cfg.tianxing_interaction_layers, cfg.tianxing_encoder_layers, cfg.tianxing_decoder_layers)
        if min(depths) < 1:
            raise ValueError("TianXing-S2S needs positive interaction, encoder and decoder depths")

        self.denoiser = Diffusion_Model(
            in_channels_atm=3 * self.schema.atm_latents,
            in_channels_bound=3 * self.schema.bound_latents,
            out_channels=self.schema.total_latents,
            num_attention_heads=cfg.tianxing_heads,
            attention_head_dim=cfg.tianxing_head_dim,
            num_layers=depths[0],
            num_layers_encoder=depths[1],
            num_layers_decoder=depths[2],
            sample_size=self.grid,
            patch_size=(1, 1),
        )
        self.denoiser.gradient_checkpointing = cfg.tianxing_checkpoint_blocks
        self.register_buffer("alphas", self.scheduler().alphas_cumprod)

    def scheduler(self):
        return UniPCMultistepScheduler(
            num_train_timesteps=self.timesteps,
            beta_start=0.0001,
            beta_end=0.02,
            beta_schedule="linear",
            solver_order=2,
            solver_type="bh2",
            prediction_type="epsilon",
            thresholding=False,
            lower_order_final=True,
            predict_x0=True,
            use_karras_sigmas=False,
            timestep_spacing="linspace",
        )

    @staticmethod
    def _validate_calendar(history, calendar, min_steps):
        if (
            calendar.ndim != 3
            or calendar.shape[0] != history.shape[0]
            or calendar.shape[2] != 2
            or calendar.shape[1] < min_steps
        ):
            raise ValueError("TianXing-S2S needs [B,T,2] calendar data covering history and forecast dates")

    def _rollout_days(self, history, calendar, frames):
        if calendar is None:
            if self.schema.requires_calendar:
                raise ValueError("TianXing-S2S native mode requires [B,T,2] calendar metadata")
            return torch.zeros((history.shape[0], frames), device=history.device, dtype=torch.float32)

        hist_len = history.shape[1]
        self._validate_calendar(history, calendar, hist_len + frames)
        days = calendar[:, hist_len:hist_len + frames, 0].to(history.device).float()
        if not ((days >= 0) & (days <= 1)).all():
            raise ValueError("TianXing-S2S first calendar feature must be a year fraction in [0,1]")
        return days * 365.0

    def _training_day(self, history, calendar, anchors, total_required):
        if calendar is None:
            if self.schema.requires_calendar:
                raise ValueError("TianXing-S2S native mode requires [B,T,2] calendar metadata")
            return torch.zeros((history.shape[0],), device=history.device, dtype=torch.float32)

        self._validate_calendar(history, calendar, total_required)
        offset = 0 if self.train_timecode_mode == "window_start" else 2
        idx = anchors + offset
        batch_idx = torch.arange(history.shape[0], device=calendar.device)
        days = calendar[batch_idx, idx.to(calendar.device), 0].to(history.device).float()
        if not ((days >= 0) & (days <= 1)).all():
            raise ValueError("TianXing-S2S first calendar feature must be a year fraction in [0,1]")
        return days * 365.0

    @torch.no_grad()
    def _encode(self, frames):
        if frames.ndim != 5:
            raise ValueError("TianXing-S2S states must have shape [B,T,C,H,W]")
        expected_channels = self.schema.total_latents if self.codec is None else self.schema.in_channels
        if frames.shape[2] != expected_channels:
            raise ValueError(f"TianXing-S2S expects {expected_channels} channels in the selected input space")
        latent = frames if self.codec is None else self.codec.model.encode(frames)
        if tuple(latent.shape[-2:]) != self.grid:
            raise ValueError("TianXing-S2S input does not match the configured latent grid")
        if latent.device != frames.device:
            latent = latent.to(frames.device, non_blocking=True)
        return latent.float() / self.latent_scale

    def _epsilon(self, history, noisy, day, timestep):
        states = torch.cat((history.flatten(1, 2), noisy), dim=1)
        out = self.denoiser(states, day, timestep, return_dict=False)[0].float()
        return out if out.device == noisy.device else out.to(noisy.device, non_blocking=True)

    @staticmethod
    def _context_pair(history):
        if history.shape[1] >= 2:
            return history[:, -2:]
        if history.shape[1] == 1:
            return history.expand(-1, 2, -1, -1, -1).contiguous()
        raise ValueError("TianXing-S2S requires at least one history frame")

    def training_loss(self, history, calendar, target, generator=None):
        if history.shape[1] < 1 or target.shape[1] < 1:
            raise ValueError("TianXing-S2S requires nonempty history and target windows")
        if self.schema.mode != "adaptive" and (history.shape[1] != 2 or target.shape[1] != 1):
            raise ValueError("TianXing-S2S trains on two history days and one future day")

        batch_size = history.shape[0]
        if history.shape[1] == 2 and target.shape[1] == 1:
            cond_frames = history
            target_frames = target
            anchors = torch.zeros((batch_size,), dtype=torch.long, device=history.device)
            total_required = 3
        elif self.training and target.shape[2] == history.shape[2]:
            full_seq = torch.cat((history, target), dim=1)
            if full_seq.shape[1] < 3:
                cond_frames = self._context_pair(history)
                target_frames = target[:, :1]
                anchors = torch.zeros((batch_size,), dtype=torch.long, device=history.device)
                total_required = history.shape[1] + 1
            else:
                num_anchors = full_seq.shape[1] - 2
                anchors = torch.randint(num_anchors, (batch_size,), device=history.device, generator=generator)
                anchor_list = anchors.tolist()
                cond_frames = torch.stack([full_seq[b, a:a + 2] for b, a in enumerate(anchor_list)], dim=0)
                target_frames = torch.stack([full_seq[b, a + 2:a + 3] for b, a in enumerate(anchor_list)], dim=0)
                total_required = full_seq.shape[1]
        else:
            cond_frames = self._context_pair(history)
            target_frames = target[:, :1]
            anchors = torch.full((batch_size,), max(0, history.shape[1] - 2), dtype=torch.long, device=history.device)
            total_required = history.shape[1] + 1

        day = self._training_day(history, calendar, anchors, total_required)
        condition = self._encode(cond_frames)
        target_latent = self._encode(target_frames)[:, 0]

        options = {"device": target_latent.device, "generator": generator}
        timestep = torch.randint(self.timesteps, (batch_size,), **options)
        alpha = self.alphas.to(target_latent.device)[timestep].view(-1, 1, 1, 1)
        noise = torch.randn(target_latent.shape, **options)
        noisy = alpha.sqrt() * target_latent + (1 - alpha).sqrt() * noise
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
        if min(frames, members) < 1 or not 1 <= steps < self.timesteps:
            raise ValueError("TianXing-S2S needs positive frames/members and steps below training timesteps")
        if self.schema.mode != "adaptive" and history.shape[1] != 2:
            raise ValueError("TianXing-S2S native mode requires two history days")

        days = self._rollout_days(history, calendar, frames).unbind(1)
        encoded = self._encode(self._context_pair(history))
        forecasts = []
        for _ in range(members):
            condition = encoded
            future = []
            for day in days:
                state = self._sample_day(condition, day, steps, generator)
                future.append(state)
                condition = torch.cat((condition[:, 1:], state), dim=1)
            latent = torch.cat(future, dim=1) * self.latent_scale
            if self.codec is None:
                forecast = latent
            else:
                forecast = self.codec.model.decode(latent, published_only=True, out_indices=self.schema.out_indices)
            if forecast.device != history.device:
                forecast = forecast.to(history.device, non_blocking=True)
            forecasts.append(forecast)
        return torch.stack(forecasts, dim=1)


if __name__ == "__main__":
    from argparse import Namespace

    from .config import TianXing_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    codec_options = TianXing_Config("smoke", "Stage1").model_config
    codec_options.update(
        img_size=[16, 24],
        in_category=list(FIELD_NAMES),
        out_category=list(FIELD_NAMES),
        label_idx=[0, len(FIELD_NAMES)],
        total_seq=[2, 1],
    )
    codec = nn.ModuleDict({"model": CodecBank(Namespace(**codec_options))}).eval().requires_grad_(False)
    options = TianXing_Config("smoke", "Stage2").model_config
    options.update(
        img_size=[16, 24],
        in_category=list(FIELD_NAMES),
        out_category=list(FIELD_NAMES[:71]),
        label_idx=[0, 71],
        total_seq=[2, 1],
    )
    model = DailyDiffusion(Namespace(**options), codec).eval()
    history = torch.randn(1, 2, len(FIELD_NAMES), 16, 24)
    calendar = torch.tensor([[[0.1, 0.0], [0.11, 0.0], [0.12, 0.0]]])
    output = model.sample_ensemble(history, calendar, frames=1, members=1, steps=2, generator=generator)
    assert output.shape == (1, 1, 1, 71, 16, 24), output.shape
    assert torch.isfinite(output).all()
    print(f"TianXing-S2S native field forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
