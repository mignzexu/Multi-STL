import json
from pathlib import Path


class DiffWind_Config:
    def __init__(self, name=None):
        config = {
            "diffwind_backbone_project": "diffwind_backbone",
            "diffwind_width": 32,
            "diffwind_multipliers": [1, 2, 4, 8],
            "diffwind_timesteps": 1000,
            "diffwind_steps": 20,
            "diffwind_validation_steps": 8,
            "diffwind_members": 4,
            "diffwind_validation_members": 2,
            "learning_rate": 1e-4,
            "weight_decay": 0.01,
        }
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid DiffWind config name {name!r}")
            path = Path(__file__).parent / "configs" / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        self.model_config = config
