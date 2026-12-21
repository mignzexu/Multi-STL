"""TianXing-S2S independent hardcoded hyperparameter presets for Stage1 (VQ codecs) and Stage2 (diffusion)."""

from copy import deepcopy

STAGE_ALIASES = {
    "1": "Stage1",
    "stage1": "Stage1",
    "codec": "Stage1",
    "2": "Stage2",
    "stage2": "Stage2",
    "diffusion": "Stage2",
}


def stage_name(name):
    try:
        return STAGE_ALIASES[str(name).lower()]
    except KeyError:
        raise ValueError("TianXing-S2S requires -ts Stage1 (VQ codecs) or -ts Stage2 (diffusion).") from None


CONFIGS = {
    "Stage1": {
        "default": {
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "tianxing_lr_scheduler": "cosine",
            "tianxing_min_lr": 5e-6,
            "tianxing_codec_widths": [256, 512, 512],
            "tianxing_codec_layers": 4,
            "tianxing_codec_groups": 8,
            "tianxing_codebook_size": 1572864,
            "tianxing_codec_decode_chunk": 5,
            "tianxing_codec_train_frames": 4,
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
        "compact": {
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "tianxing_lr_scheduler": "cosine",
            "tianxing_min_lr": 5e-6,
            "tianxing_codec_widths": [32, 64, 64],
            "tianxing_codec_layers": 2,
            "tianxing_codec_groups": 8,
            "tianxing_codebook_size": 1024,
            "tianxing_codec_decode_chunk": 5,
            "tianxing_codec_train_frames": 4,
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
        "smoke": {
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "tianxing_lr_scheduler": "cosine",
            "tianxing_min_lr": 5e-6,
            "tianxing_codec_widths": [8, 8, 8],
            "tianxing_codec_layers": 1,
            "tianxing_codec_groups": 4,
            "tianxing_codebook_size": 8,
            "tianxing_codec_decode_chunk": 5,
            "tianxing_codec_train_frames": 3,
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
    },
    "Stage2": {
        "default": {
            "learning_rate": 1e-4,
            "weight_decay": 0.04,
            "tianxing_lr_scheduler": "warmup_cosine",
            "tianxing_lr_warmup_steps": 1500,
            "tianxing_min_lr_factor": 4e-6,
            "tianxing_codec_project": "tianxing_vq",
            "tianxing_heads": 8,
            "tianxing_head_dim": 128,
            "tianxing_interaction_layers": 20,
            "tianxing_encoder_layers": 6,
            "tianxing_decoder_layers": 10,
            "tianxing_checkpoint_blocks": True,
            "tianxing_timesteps": 1000,
            "tianxing_steps": 15,
            "tianxing_validation_steps": 4,
            "tianxing_members": 4,
            "tianxing_validation_members": 2,
            "tianxing_train_timecode_mode": "target_day",
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
        "compact": {
            "learning_rate": 1e-4,
            "weight_decay": 0.04,
            "tianxing_lr_scheduler": "warmup_cosine",
            "tianxing_lr_warmup_steps": 1500,
            "tianxing_min_lr_factor": 4e-6,
            "tianxing_codec_project": "tianxing_vq_compact",
            "tianxing_heads": 4,
            "tianxing_head_dim": 64,
            "tianxing_interaction_layers": 4,
            "tianxing_encoder_layers": 2,
            "tianxing_decoder_layers": 2,
            "tianxing_checkpoint_blocks": False,
            "tianxing_timesteps": 1000,
            "tianxing_steps": 15,
            "tianxing_validation_steps": 4,
            "tianxing_members": 4,
            "tianxing_validation_members": 2,
            "tianxing_train_timecode_mode": "target_day",
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
        "smoke": {
            "learning_rate": 1e-4,
            "weight_decay": 0.04,
            "tianxing_lr_scheduler": "warmup_cosine",
            "tianxing_lr_warmup_steps": 2,
            "tianxing_min_lr_factor": 4e-6,
            "tianxing_codec_project": "tianxing_vq_smoke",
            "tianxing_heads": 2,
            "tianxing_head_dim": 8,
            "tianxing_interaction_layers": 1,
            "tianxing_encoder_layers": 1,
            "tianxing_decoder_layers": 1,
            "tianxing_checkpoint_blocks": False,
            "tianxing_timesteps": 8,
            "tianxing_steps": 2,
            "tianxing_validation_steps": 2,
            "tianxing_members": 2,
            "tianxing_validation_members": 1,
            "tianxing_train_timecode_mode": "target_day",
            "tianxing_adapt_to_dataset": True,
            "tianxing_adaptive_atm_latents": 6,
            "tianxing_adaptive_bound_latents": 2,
        },
    },
}


class TianXing_Config:
    def __init__(self, name=None, stage="Stage1"):
        stage = stage_name(stage)
        stage_configs = CONFIGS[stage]
        mc = "default" if name is None else name
        if mc not in stage_configs:
            available = ", ".join(sorted(stage_configs))
            raise ValueError(f"Unknown TianXing-S2S {stage} -mc {mc!r}; expected one of: {available}")
        self.model_config = deepcopy(stage_configs[mc])
