import json
from pathlib import Path


class WIND_Config:
    def __init__(self, name=None):
        config = {
            "wind_static_variables": ["orography", "lsm"],
            "wind_width": 24,
            "wind_heads": 4,
            "wind_depth": 3,
            "wind_noise_condition": False,
            "wind_steps": 15,
            "wind_validation_steps": 5,
            "wind_members": 4,
            "wind_validation_members": 2,
            "learning_rate": 1e-4,
            "weight_decay": 0.0,
        }
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid WIND config name {name!r}")
            path = Path(__file__).parent / "configs" / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        self.model_config = config
