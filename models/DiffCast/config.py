import json
from pathlib import Path


class DiffCast_Config:
    def __init__(self, name=None):
        self.model_config = {
            "diffcast_source_project": "diffcast_backbone",
            "diffcast_freeze_backbone": True,
            "diffcast_fragment_frames": 6,
            "diffcast_filters": 64,
            "diffcast_timesteps": 1000,
            "diffcast_steps": 50,
            "diffcast_validation_steps": 20,
            "diffcast_members": 4,
            "diffcast_validation_members": 2,
            "diffcast_loss_alpha": 0.5,
            "diffcast_objective": "epsilon",
            "learning_rate": 2e-4,
            "weight_decay": 0.0,
        }
        if name in (None, "default"):
            return
        if not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid DiffCast config name {name!r}")
        path = Path(__file__).parent / "configs" / f"{name}.json"
        with path.open(encoding="utf-8") as handle:
            self.model_config.update(json.load(handle))
