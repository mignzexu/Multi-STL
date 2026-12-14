import json
from pathlib import Path


def stage_name(name):
    if str(name).lower() in {"stage2", "2", "low"}:
        return "Stage2"
    if str(name).lower() in {"stage3", "3", "high"}:
        return "Stage3"
    raise ValueError("DuoCast Stage1 uses gsta or simvp_incepu. Select -ts Stage2 or Stage3 for DuoCast.")


class DuoCast_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "duocast_timesteps": 1000,
            "duocast_steps": 20,
            "duocast_validation_steps": 8,
            "duocast_members": 4,
            "duocast_validation_members": 2,
        }
        if stage == "Stage2":
            config.update(
                duocast_backbone_project="duocast_backbone",
                duocast_fragment_frames=6,
                duocast_filters=16,
                duocast_front_width=16,
                duocast_intense_threshold=0.0005,
                duocast_cutoff=0.2,
            )
        else:
            config.update(
                duocast_low_project="duocast_low",
                duocast_codec_project="cascast_codec",
                duocast_latent_width=32,
                duocast_latent_heads=4,
                duocast_latent_depth=[1, 1],
                duocast_low_condition_steps=8,
                duocast_joint_low=True,
                duocast_low_weight=1.0,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid DuoCast config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
