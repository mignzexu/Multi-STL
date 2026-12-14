"""CasFormer frame encoding, sequence aggregation, and latent sampling."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from diffusers.models import AutoencoderKL


def _phase(position, width):
    bands = torch.arange(width // 2, device=position.device, dtype=torch.float32)
    frequency = torch.exp(bands * (-math.log(10000) / len(bands)))
    return position.float().reshape(-1, 1) * frequency[None]


def _grid_embedding(height, width, features):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    longitude = _phase(x, features // 2)
    latitude = _phase(y, features // 2)
    return torch.cat((longitude.sin(), longitude.cos(), latitude.sin(), latitude.cos()), dim=-1)[None]


class DiffusionTime(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(256, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, index):
        angles = _phase(index, 256)
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))


class PatchProjection(nn.Module):
    def __init__(self, channels, width, patch):
        super().__init__()
        self.proj = nn.Conv2d(channels, width, patch, stride=patch)

    def forward(self, image):
        return self.proj(image).flatten(2).transpose(1, 2)


class TokenAttention(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)

    def forward(self, tokens):
        batch, patches, width = tokens.shape
        q, k, v = self.qkv(tokens).reshape(batch, patches, 3, self.heads, width // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        result = F.scaled_dot_product_attention(q, k, v)
        return self.proj(result.transpose(1, 2).reshape(batch, patches, width))


class FeedForward(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, 4 * width)
        self.fc2 = nn.Linear(4 * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def _modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.attn = TokenAttention(width, heads)
        self.mlp = FeedForward(width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, tokens, embedding):
        a_shift, a_scale, a_gate, m_shift, m_scale, m_gate = self.adaLN_modulation(embedding).chunk(6, dim=1)
        tokens = tokens + a_gate[:, None] * self.attn(_modulate(self.norm1(tokens), a_shift, a_scale))
        return tokens + m_gate[:, None] * self.mlp(_modulate(self.norm2(tokens), m_shift, m_scale))


class PatchOutput(nn.Module):
    def __init__(self, width, patch_elements):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.linear = nn.Linear(width, patch_elements)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, width * 2))

    def forward(self, x, embedding):
        shift, scale = self.adaLN_modulation(embedding).chunk(2, dim=1)
        return self.linear(_modulate(self.norm_final(x), shift, scale))


class ObservationContext(nn.Module):
    def __init__(self, channels, history_frames, patch, frame_width, width, heads):
        super().__init__()
        self.patch = PatchProjection(channels, frame_width, patch)
        self.aggregate = nn.Linear(history_frames * frame_width, width)
        self.norm = nn.LayerNorm(width)
        self.attention = nn.MultiheadAttention(width, heads, batch_first=True)
        self.history_frames = history_frames

    def forward(self, query, observations, position):
        if observations is None or observations.shape[1] != self.history_frames:
            raise ValueError(f"CasFormer history mode requires {self.history_frames} observation frames")
        tokens = self.patch(observations.flatten(0, 1)) + position
        batch = observations.shape[0]
        tokens = tokens.unflatten(0, (batch, self.history_frames)).transpose(1, 2).flatten(2)
        context = self.aggregate(tokens)
        signal, _ = self.attention(self.norm(query), context, context, need_weights=False)
        return query + signal


class ForecastDiT(nn.Module):
    def __init__(self, grid, channels, frames, patch, frame_width, sequence_width,
                 frame_heads, sequence_heads, frame_depth, sequence_depth, history_frames=0):
        super().__init__()
        if min(patch, channels, frames, frame_width, sequence_width, frame_heads, sequence_heads,
               frame_depth, sequence_depth) < 1 or frame_width % 4:
            raise ValueError("CasFormer dimensions must be positive and frame width divisible by four")
        if any(size % patch for size in grid) or frame_width % frame_heads or sequence_width % sequence_heads:
            raise ValueError("CasFormer requires a divisible patch grid and attention widths")
        self.grid = tuple(grid)
        self.frames = frames
        self.patch = patch
        self.channels = channels
        self.patch_grid = tuple(size // patch for size in grid)
        self.x_embedder = PatchProjection(2 * channels, frame_width, patch)
        self.t_embedder = DiffusionTime(frame_width)
        self.aggr_t_embedder = DiffusionTime(sequence_width)
        self.register_buffer("pos_embed", _grid_embedding(*self.patch_grid, frame_width))
        self.encoder_blocks = nn.ModuleList(DiTBlock(frame_width, frame_heads) for _ in range(frame_depth))
        self.enc2hidden_linear = nn.Linear(frame_width * frames, sequence_width)
        self.blocks = nn.ModuleList(DiTBlock(sequence_width, sequence_heads) for _ in range(sequence_depth))
        self.observations = (
            ObservationContext(channels, history_frames, patch, frame_width, sequence_width, sequence_heads)
            if history_frames else None
        )
        self.final_layer = PatchOutput(sequence_width, patch**2 * frames * channels)
        self.apply(self._init_linear)
        nn.init.xavier_uniform_(self.x_embedder.proj.weight.flatten(1))
        nn.init.zeros_(self.x_embedder.proj.bias)
        for time in (self.t_embedder, self.aggr_t_embedder):
            nn.init.normal_(time.mlp[0].weight, std=0.02)
            nn.init.normal_(time.mlp[2].weight, std=0.02)
        for block in [*self.encoder_blocks, *self.blocks, self.final_layer]:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.linear.weight)

    @staticmethod
    def _init_linear(layer):
        if isinstance(layer, nn.Linear):
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, joined, time, observations=None):
        batch = joined.shape[0]
        if tuple(joined.shape[1:]) != (self.frames, 2 * self.channels, *self.grid):
            raise ValueError("CasFormer received a different frame count, latent channels or grid")
        tokens = self.x_embedder(joined.flatten(0, 1)) + self.pos_embed
        frame_time = self.t_embedder(time).repeat_interleave(self.frames, dim=0)
        for layer in self.encoder_blocks:
            tokens = layer(tokens, frame_time)
        tokens = tokens.reshape(batch, self.frames, tokens.shape[1], tokens.shape[2])
        sequence = self.enc2hidden_linear(tokens.transpose(1, 2).flatten(2))
        if self.observations is not None:
            sequence = self.observations(sequence, observations, self.pos_embed)
        sequence_time = self.aggr_t_embedder(time)
        for layer in self.blocks:
            sequence = layer(sequence, sequence_time)
        tiles = self.final_layer(sequence, sequence_time)
        rows, cols = self.patch_grid
        tiles = tiles.reshape(batch, rows, cols, self.patch, self.patch, self.frames, self.channels)
        return tiles.permute(0, 5, 6, 1, 3, 2, 4).reshape(batch, self.frames, self.channels, *self.grid)


class CasFormer(nn.Module):
    def __init__(self, **dimensions):
        super().__init__()
        self.model = ForecastDiT(**dimensions)

    def forward(self, noisy, time, coarse, history=None):
        return self.model(torch.cat((noisy, coarse), dim=2), time, history)


class LatentDiffusion(nn.Module):
    def __init__(self, denoiser, timesteps, unconditional_probability, guidance):
        super().__init__()
        if timesteps < 2 or not 0 <= unconditional_probability <= 1 or not math.isfinite(guidance) or guidance < 0:
            raise ValueError("Invalid CasCast diffusion schedule or classifier-free guidance")
        self.denoiser = denoiser
        self.timesteps = timesteps
        self.unconditional_probability = unconditional_probability
        self.guidance = guidance
        self.register_buffer("alphas", (1 - torch.linspace(1e-4, 0.02, timesteps)).cumprod(0))

    def loss(self, target, coarse, history=None, *, generator=None, drop_condition=True):
        t = torch.randint(self.timesteps, (target.shape[0],), device=target.device, generator=generator)
        alpha = self.alphas[t].reshape(-1, 1, 1, 1, 1)
        noise = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        if drop_condition and self.unconditional_probability:
            keep = torch.rand(alpha.shape, device=target.device, generator=generator) >= self.unconditional_probability
            coarse = coarse * keep
            if history is not None:
                history = history * keep
        return F.mse_loss(self.denoiser(noisy, t, coarse, history), noise)

    @torch.no_grad()
    def sample(self, coarse, steps, history=None, *, generator=None):
        if not 1 <= steps <= self.timesteps:
            raise ValueError("CasCast sampling steps must be within the trained noise schedule")
        z = torch.randn(coarse.shape, device=coarse.device, dtype=coarse.dtype, generator=generator)
        stride = self.timesteps // steps
        if self.guidance != 1:
            empty_coarse = torch.zeros_like(coarse)
            empty_history = torch.zeros_like(history) if history is not None else None
        for step in range((steps - 1) * stride, -1, -stride):
            t = torch.full((coarse.shape[0],), step, device=coarse.device, dtype=torch.long)
            eps = self.denoiser(z, t, coarse, history)
            if self.guidance != 1:
                baseline = self.denoiser(z, t, empty_coarse, empty_history)
                eps = baseline + self.guidance * (eps - baseline)
            alpha = self.alphas[step]
            clean = ((z - (1 - alpha).sqrt() * eps) / alpha.sqrt()).clamp(-13, 13)
            if step == 0:
                return clean
            next_alpha = self.alphas[step - stride]
            z = next_alpha.sqrt() * clean + (1 - next_alpha).sqrt() * eps


class FrameCodec(nn.Module):
    def __init__(self, configs):
        super().__init__()
        widths = tuple(configs.cascast_vae_widths)
        groups = configs.cascast_vae_groups
        if groups < 1 or not widths or min(widths) < groups or any(width % groups for width in widths):
            raise ValueError("CasCast VAE widths must be divisible by its normalization groups")
        self.factor = 2 ** (len(widths) - 1)
        if any(size % self.factor for size in configs.img_size):
            raise ValueError("CasCast input grid must be divisible by the VAE downsampling factor")
        self.latent_channels = configs.cascast_latent_channels
        channels = len(configs.out_category)
        self.net = AutoencoderKL(
            in_channels=channels, out_channels=channels,
            down_block_types=("DownEncoderBlock2D",) * len(widths),
            up_block_types=("UpDecoderBlock2D",) * len(widths),
            block_out_channels=widths, layers_per_block=configs.cascast_vae_layers,
            latent_channels=self.latent_channels, norm_num_groups=groups,
        )

    def encode(self, frames, *, stochastic=False, generator=None):
        posterior = self.net.encode(frames.flatten(0, 1)).latent_dist
        latent = posterior.sample(generator=generator) if stochastic else posterior.mode()
        return latent.unflatten(0, frames.shape[:2])

    def decode(self, latent):
        pixels = self.net.decode(latent.flatten(0, 1)).sample
        return pixels.unflatten(0, latent.shape[:2])

    def reconstruct(self, frames, *, stochastic):
        posterior = self.net.encode(frames.flatten(0, 1)).latent_dist
        latent = posterior.sample() if stochastic else posterior.mode()
        pixels = self.net.decode(latent).sample
        return pixels.unflatten(0, frames.shape[:2]), posterior.kl().mean()

    def forward(self, frames):
        return self.decode(self.encode(frames))


class PatchDiscriminator(nn.Module):
    """Patch-level adversarial scoring for the optional VAE-GAN training stage."""

    def __init__(self, channels, width=32):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, width, 4, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(width, 2 * width, 4, stride=2, padding=1),
            nn.GroupNorm(8, 2 * width),
            nn.LeakyReLU(0.2),
            nn.Conv2d(2 * width, 4 * width, 3, stride=1, padding=1),
            nn.GroupNorm(8, 4 * width),
            nn.LeakyReLU(0.2),
            nn.Conv2d(4 * width, 1, 3, stride=1, padding=1),
        )

    def forward(self, frames):
        return self.layers(frames.flatten(0, 1))


class Cascade(nn.Module):
    def __init__(self, backbone, codec, cfg):
        super().__init__()
        self.backbone = backbone
        self.codec = codec
        self.use_history = cfg.cascast_use_history
        self.frames = tuple(cfg.total_seq)
        self.scale = cfg.cascast_latent_scale
        if not 0 < self.scale < float("inf"):
            raise ValueError("CasCast latent scale must be positive and finite")
        denoiser = CasFormer(
            grid=tuple(size // codec.model.factor for size in cfg.img_size),
            channels=codec.model.latent_channels, frames=self.frames[1], patch=cfg.cascast_patch_size,
            frame_width=cfg.cascast_frame_width, sequence_width=cfg.cascast_sequence_width,
            frame_heads=cfg.cascast_frame_heads, sequence_heads=cfg.cascast_sequence_heads,
            frame_depth=cfg.cascast_frame_depth, sequence_depth=cfg.cascast_sequence_depth,
            history_frames=self.frames[0] if self.use_history else 0,
        )
        self.diffusion = LatentDiffusion(
            denoiser, cfg.cascast_timesteps, cfg.cascast_unconditional_probability, cfg.cascast_guidance,
        )

    @torch.no_grad()
    def condition(self, history):
        coarse = self.backbone(history)
        if isinstance(coarse, dict):
            coarse = coarse["pred"]
        if coarse.shape != (history.shape[0], self.frames[1], *history.shape[2:]):
            raise ValueError(f"CasCast backbone output has unexpected shape {tuple(coarse.shape)}")
        encoded = self.codec.model.encode(coarse) * self.scale
        observations = self.codec.model.encode(history) * self.scale if self.use_history else None
        return encoded, observations

    def training_loss(self, history, future, *, generator=None, drop_condition=True):
        coarse, observations = self.condition(history)
        with torch.no_grad():
            target = self.codec.model.encode(future, stochastic=drop_condition, generator=generator) * self.scale
        return self.diffusion.loss(target, coarse, observations, generator=generator, drop_condition=drop_condition)

    @torch.no_grad()
    def forecast_block(self, history, steps, generator):
        coarse, observations = self.condition(history)
        latent = self.diffusion.sample(coarse, steps, observations, generator=generator)
        return self.codec.model.decode(latent / self.scale)


if __name__ == "__main__":
    from argparse import Namespace

    from ..SimVP_gSTA.config import gSTA_Config
    from ..SimVP_gSTA.gSTA_model import gSTA_Model
    from .config import CasCast_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    backbone_cfg = gSTA_Config().model_config | {
        "total_seq": [2, 2], "img_size": [16, 16], "in_category": ["tp"], "out_category": ["tp"],
        "hid_S": 8, "hid_T": 16, "N_T": 2, "mlp_ratio": 2, "drop_path": 0.0, "gpu_count": 0,
    }
    backbone = gSTA_Model(Namespace(**backbone_cfg)).eval().requires_grad_(False)
    options = CasCast_Config(None, "Stage3").model_config
    options.update(total_seq=[2, 2], img_size=[16, 16], out_category=["tp"],
                   cascast_vae_widths=[8, 8, 8], cascast_vae_groups=4, cascast_vae_layers=1,
                   cascast_latent_channels=2, cascast_frame_width=16, cascast_sequence_width=16,
                   cascast_frame_heads=2, cascast_sequence_heads=2, cascast_frame_depth=1,
                   cascast_sequence_depth=1, cascast_timesteps=8)
    cfg = Namespace(**options)
    codec = nn.ModuleDict({"model": FrameCodec(cfg)}).eval().requires_grad_(False)
    model = Cascade(backbone, codec, cfg).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    output = model.forecast_block(history, steps=2, generator=generator)
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"CasCast VAE and CasFormer forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
