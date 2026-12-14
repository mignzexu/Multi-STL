import json
from pathlib import Path


def stage_name(name):
    if str(name).lower() in {"stage1", "1", "codec"}:
        return "Stage1"
    if str(name).lower() in {"stage2", "2", "diffusion"}:
        return "Stage2"
    raise ValueError("LaDCast requires -ts Stage1 (DCAE) or -ts Stage2 (diffusion).")


class LaDCast_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
            "ladcast_static_variables": ["orography", "lsm"],
        }
        if stage == "Stage1":
            config.update(
                ladcast_codec_widths=[32, 64, 64, 128],
                ladcast_codec_layers=[2, 2, 2, 2],
                ladcast_codec_head=16,
                ladcast_latent_channels=8,
            )
        else:
            config.update(
                ladcast_codec_project="ladcast_dcae",
                ladcast_heads=4,
                ladcast_rope_dims=[8, 12, 12],
                ladcast_joint_layers=2,
                ladcast_single_layers=4,
                ladcast_refiner_layers=1,
                ladcast_mlp_ratio=4.0,
                ladcast_latent_scale=1.0,
                ladcast_sigma_data=0.5,
                ladcast_sigma_min=0.002,
                ladcast_sigma_max=80.0,
                ladcast_steps=20,
                ladcast_validation_steps=6,
                ladcast_members=4,
                ladcast_validation_members=2,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid LaDCast config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
