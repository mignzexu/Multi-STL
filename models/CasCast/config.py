import json
from pathlib import Path


def stage_name(name):
    if str(name).lower() in {"stage2", "2", "codec"}:
        return "Stage2"
    if str(name).lower() in {"stage3", "3", "diffusion"}:
        return "Stage3"
    raise ValueError("CasCast Stage1 uses gsta or simvp_incepu. Select -ts Stage2 or Stage3 for CasCast.")


class CasCast_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {
            "train_stage": stage,
            "cascast_vae_widths": [32, 64, 64],
            "cascast_vae_groups": 8,
            "cascast_vae_layers": 2,
            "cascast_latent_channels": 4,
            "cascast_kl_weight": 1e-6,
            "cascast_disc_weight": 0.0,
            "cascast_disc_start": 25001,
            "learning_rate": 1e-4 if stage == "Stage2" else 5e-4,
            "weight_decay": 1e-5 if stage == "Stage2" else 0.0,
        }
        if stage == "Stage3":
            config.update(
                cascast_backbone_project="cascast_backbone",
                cascast_codec_project="cascast_codec",
                cascast_frame_width=64,
                cascast_sequence_width=128,
                cascast_frame_heads=4,
                cascast_sequence_heads=8,
                cascast_frame_depth=4,
                cascast_sequence_depth=4,
                cascast_patch_size=2,
                cascast_use_history=True,
                cascast_latent_scale=1.0,
                cascast_steps=20,
                cascast_validation_steps=8,
                cascast_timesteps=1000,
                cascast_members=4,
                cascast_validation_members=2,
                cascast_unconditional_probability=0.1,
                cascast_guidance=1.0,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid CasCast config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
