"""FlowCast hyperparameter presets for Stage1 (autoencoder) and Stage2 (latent flow)."""

from copy import deepcopy

STAGE_ALIASES = {
    "1": "Stage1",
    "stage1": "Stage1",
    "2": "Stage2",
    "stage2": "Stage2",
}


def stage_name(stage):
    try:
        return STAGE_ALIASES[str(stage).lower()]
    except KeyError:
        raise ValueError("FlowCast requires -ts Stage1 (autoencoder) or Stage2 (forecast)") from None


CONFIGS = {
    "Stage1": {
        "default": {
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "flowcast_lr_warmup": 0.2,
            "flowcast_min_lr_ratio": 1e-3,
            "flowcast_vae_widths": [128, 256, 512, 512],
            "flowcast_vae_layers": 2,
            "flowcast_vae_groups": 32,
            "flowcast_latent_channels": 4,
            "flowcast_codec_batch": 8,
            "flowcast_kl_weight": 1e-4,
            "flowcast_disc_weight": 0.5,
            "flowcast_disc_warmup_epochs": 35,
            "flowcast_codec_clip_norm": 1.0,
        },
        "smoke": {
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "flowcast_lr_warmup": 0.2,
            "flowcast_min_lr_ratio": 1e-3,
            "flowcast_vae_widths": [8, 16, 16, 16],
            "flowcast_vae_layers": 1,
            "flowcast_vae_groups": 4,
            "flowcast_latent_channels": 4,
            "flowcast_codec_batch": 4,
            "flowcast_kl_weight": 1e-4,
            "flowcast_disc_weight": 0.5,
            "flowcast_disc_warmup_epochs": 0,
            "flowcast_codec_clip_norm": 1.0,
        },
    },
    "Stage2": {
        "default": {
            "learning_rate": 5e-4,
            "weight_decay": 1e-4,
            "flowcast_lr_warmup": 0.01,
            "flowcast_min_lr_ratio": 0.01,
            "flowcast_codec_project": "flowcast_vae",
            "flowcast_base_units": 192,
            "flowcast_depth": [4, 4],
            "flowcast_heads": 4,
            "flowcast_dropout": 0.1,
            "flowcast_sigma": 0.01,
            "flowcast_ema_decay": 0.999,
            "flowcast_calibration_windows": 256,
            "flowcast_steps": 10,
            "flowcast_members": 8,
            "flowcast_validation_members": 1,
            "flowcast_grad_clip_norm": 1.0,
        },
        "smoke": {
            "learning_rate": 5e-4,
            "weight_decay": 1e-4,
            "flowcast_lr_warmup": 0.01,
            "flowcast_min_lr_ratio": 0.01,
            "flowcast_codec_project": "flowcast_vae_smoke",
            "flowcast_base_units": 16,
            "flowcast_depth": [1, 1],
            "flowcast_heads": 2,
            "flowcast_dropout": 0.1,
            "flowcast_sigma": 0.01,
            "flowcast_ema_decay": 0.999,
            "flowcast_calibration_windows": 4,
            "flowcast_steps": 2,
            "flowcast_members": 2,
            "flowcast_validation_members": 1,
            "flowcast_grad_clip_norm": 1.0,
        },
    },
}


class FlowCast_Config:
    def __init__(self, name=None, stage="Stage1"):
        stage = stage_name(stage)
        stage_configs = CONFIGS[stage]
        mc = "default" if name is None else name
        if mc not in stage_configs:
            available = ", ".join(sorted(stage_configs))
            raise ValueError(f"Unknown FlowCast {stage} -mc {mc!r}; expected one of: {available}")
        self.model_config = deepcopy(stage_configs[mc])
