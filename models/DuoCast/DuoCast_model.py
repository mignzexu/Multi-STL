"""Two-band precipitation diffusion on the WeatherBench grid."""

import torch
from torch import nn

from ..DiffCast.DiffCast_model import DiffCastNet, GlobalNet
from ..PreDiff.PreDiff_model import PreDiffModel


class SpectralBands(nn.Module):
    """Orthogonal projection on the low frequencies of a forecast block."""

    axes = (1, 3, 4)

    def __init__(self, cutoff):
        super().__init__()
        if not 0 < cutoff < 0.5:
            raise ValueError("DuoCast cutoff must be in (0, 0.5) cycles per sample")
        self.cutoff = cutoff

    def forward(self, field):
        size = tuple(field.shape[axis] for axis in self.axes)
        options = {"device": field.device, "dtype": torch.float32}
        time = torch.fft.fftfreq(size[0], **options)[:, None, None, None]
        height = torch.fft.fftfreq(size[1], **options)[None, None, :, None]
        width = torch.fft.rfftfreq(size[2], **options)[None, None, None, :]
        mask = time.square() + height.square() + width.square() <= self.cutoff ** 2
        # Half-precision CUDA FFT has size constraints on the time and grid axes.
        field = field.float() if field.dtype in (torch.float16, torch.bfloat16) else field
        spectrum = torch.fft.rfftn(field, dim=self.axes)
        return torch.fft.irfftn(spectrum * mask, s=size, dim=self.axes)

    def high(self, field):
        return field - self(field)


class AirConvolution(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(1, width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, width, 5, padding=4, dilation=2, groups=width),
            nn.SiLU(),
        )
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0), groups=width)

    def forward(self, frames):
        features = self.spatial(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])
        return self.temporal(features.transpose(1, 2)).transpose(1, 2)


class WeatherFront(nn.Module):
    def __init__(self, width, mean, std, threshold):
        super().__init__()
        if width < 2 or width % 2 or std <= 0 or threshold <= 0:
            raise ValueError("DuoCast requires even front width, positive scale and positive rain threshold")
        self.mean = mean
        self.std = std
        self.threshold = threshold
        self.general = AirConvolution(width // 2)
        self.intense = AirConvolution(width // 2)
        self.query = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.key = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.value = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.output = nn.Conv2d(width, width, 1)
        self.scale = width ** -0.5

    def forward(self, forecast):
        physical = forecast * self.std + self.mean
        intense = torch.where(physical >= self.threshold, physical / self.std, 0)
        front = torch.cat((self.general(forecast), self.intense(intense)), dim=2)
        first = front[:, :1].expand_as(front)
        previous = torch.cat((front[:, :1], front[:, :-1]), dim=1)
        references = torch.stack((first, previous), dim=2)
        query = self.query(front.flatten(0, 1)).unflatten(0, front.shape[:2])
        key = self.key(references.flatten(0, 2)).unflatten(0, references.shape[:3])
        value = self.value(references.flatten(0, 2)).unflatten(0, references.shape[:3])
        weights = (query.unsqueeze(2) * key).sum(dim=3, keepdim=True).mul(self.scale).softmax(dim=2)
        attended = (weights * value).sum(dim=2)
        return front + self.output(attended.flatten(0, 1)).unflatten(0, front.shape[:2])


class PrecipFlow(DiffCastNet):
    """Low-band diffusion with a front-conditioned spatiotemporal residual U-Net."""

    def __init__(self, backbone, configs):
        cfg = configs
        base = cfg.duocast_filters
        super().__init__(backbone, 1, cfg.duocast_fragment_frames, base, cfg.duocast_timesteps, 1.0, "v")
        self.bands = SpectralBands(cfg.duocast_cutoff)
        metric = cfg.std_params["metric"]
        mean = torch.as_tensor(metric["mean"]).item()
        std = torch.as_tensor(metric["std"]).item()
        self.front = WeatherFront(cfg.duocast_front_width, mean, std, cfg.duocast_intense_threshold)
        self.ctx_net = GlobalNet(1 + cfg.duocast_front_width, (base, base, 2 * base, 4 * base, 8 * base))
        self.front_width = cfg.duocast_front_width

    def _forecast_and_context(self, x):
        coarse = self.backbone(x)
        if isinstance(coarse, dict):
            coarse = coarse["pred"]
        if coarse.ndim != 5 or coarse.shape[1] % self.fragment or coarse.shape[2:] != x.shape[2:]:
            raise ValueError("DuoCast backbone must predict full fragments on the input grid")
        baseline = self.bands(coarse)
        front = self.front(coarse)
        empty = x.new_zeros(x.shape[0], x.shape[1], self.front_width, *x.shape[-2:])
        local, global_prior = self.ctx_net(
            torch.cat((x, empty), dim=2), torch.cat((baseline, front), dim=2),
        )
        local_prior = tuple(history + forecast for history, forecast in zip(local, global_prior))
        return baseline, (local_prior, global_prior)

    def training_loss(self, x, y, generator=None):
        return super().training_loss(x, self.bands(y), generator)

    def sample_block(self, x, steps, generator=None):
        return self.bands(super().sample_block(x, steps, generator))


class MicroDynamic(nn.Module):
    """Attention-based latent high-band correction conditioned on a sampled low forecast."""

    def __init__(self, low, codec, configs):
        super().__init__()
        self.low = low
        self.codec = codec
        self.low_steps = configs.duocast_low_condition_steps
        if not 1 <= self.low_steps <= low.timesteps:
            raise ValueError("DuoCast conditioning steps must be within the Stage2 training schedule")
        self.joint_low = configs.duocast_joint_low
        self.low_weight = configs.duocast_low_weight
        if self.joint_low and self.low_weight <= 0:
            raise ValueError("DuoCast joint training requires a positive low-band loss weight")
        if not self.joint_low:
            self.low.requires_grad_(False).eval()
        latent_names = list(range(codec.model.latent_channels))
        past, future = configs.total_seq
        self.diffusion = PreDiffModel({
            "total_seq": [past + future, future],
            "in_category": latent_names,
            "out_category": latent_names,
            "label_idx": [0, len(latent_names)],
            "img_size": [size // codec.model.factor for size in configs.img_size],
            "prediff_base_units": configs.duocast_latent_width,
            "prediff_num_heads": configs.duocast_latent_heads,
            "prediff_depth": configs.duocast_latent_depth,
            "prediff_timesteps": configs.duocast_timesteps,
            "prediff_inference_timesteps": configs.duocast_steps,
        })

    def train(self, mode=True):
        super().train(mode)
        if not self.joint_low:
            self.low.eval()
        return self

    @torch.no_grad()
    def _condition(self, x, generator):
        low = self.low.sample_block(x, self.low_steps, generator)
        condition = self.codec.model.encode(torch.cat((x, low), dim=1)).float()
        return low, condition

    def training_loss(self, x, y, generator=None):
        _, condition = self._condition(x, generator)
        with torch.no_grad():
            target = self.codec.model.encode(self.low.bands.high(y)).float()
        loss = self.diffusion.training_loss(condition, target, generator=generator)
        if self.joint_low:
            loss = loss + self.low_weight * self.low.training_loss(x, y, generator)
        return loss

    @torch.no_grad()
    def sample_block(self, x, steps, generator=None):
        low, condition = self._condition(x, generator)
        latent = self.diffusion.sample(condition, sample_steps=steps, generator=generator)
        return low + self.low.bands.high(self.codec.model.decode(latent))


if __name__ == "__main__":
    from argparse import Namespace

    from ..CasCast.CasCast_model import FrameCodec
    from ..SimVP_gSTA.config import gSTA_Config
    from ..SimVP_gSTA.gSTA_model import gSTA_Model
    from .config import DuoCast_Config

    torch.manual_seed(7)
    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(7)
    backbone_cfg = gSTA_Config().model_config | {
        "total_seq": [2, 2], "img_size": [16, 16], "in_category": ["tp"], "out_category": ["tp"],
        "hid_S": 8, "hid_T": 16, "N_T": 2, "mlp_ratio": 2, "drop_path": 0.0, "gpu_count": 0,
    }
    backbone = gSTA_Model(Namespace(**backbone_cfg)).eval().requires_grad_(False)
    low_options = DuoCast_Config(None, "Stage2").model_config
    low_options.update(duocast_filters=8, duocast_fragment_frames=1, duocast_front_width=4, duocast_timesteps=8,
                       std_params={"metric": {"mean": [0.0], "std": [1.0]}})
    low = PrecipFlow(backbone, Namespace(**low_options))
    options = DuoCast_Config(None, "Stage3").model_config
    options.update(total_seq=[2, 2], img_size=[16, 16], duocast_timesteps=8,
                   duocast_low_condition_steps=2, duocast_latent_width=8, duocast_latent_heads=2)
    codec_cfg = Namespace(img_size=options["img_size"], out_category=["tp"], cascast_vae_widths=[8, 8, 8],
                          cascast_vae_groups=4, cascast_vae_layers=1, cascast_latent_channels=2)
    codec = nn.ModuleDict({"model": FrameCodec(codec_cfg)}).eval().requires_grad_(False)
    model = MicroDynamic(low, codec, Namespace(**options)).eval()
    history = torch.randn(1, 2, 1, 16, 16)
    output = model.sample_block(history, steps=2, generator=generator)
    assert output.shape == (1, 2, 1, 16, 16), output.shape
    assert torch.isfinite(output).all()
    print(f"DuoCast low and high frequency forecast: {tuple(history.shape)} -> {tuple(output.shape)}")
