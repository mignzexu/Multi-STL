import json
from pathlib import Path


def stage_name(name):
    if str(name).lower() in {"stage1", "1", "forecast"}:
        return "Stage1"
    if str(name).lower() in {"stage2", "2", "residual"}:
        return "Stage2"
    raise ValueError("ArchesWeatherGen requires -ts Stage1 (forecast) or -ts Stage2 (residual).")


class Arches_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {
            "arches_patch": 2,
            "arches_window": [4, 4],
            "arches_width": 48,
            "arches_heads": 4,
            "arches_depth": [2, 4, 4, 2],
            "arches_static_variables": ["orography", "lsm"],
            "learning_rate": 3e-4,
            "weight_decay": 0.01,
        }
        if stage == "Stage2":
            config.update(
                arches_forecast_project="arches_surface",
                arches_residual_scale=1.0,
                arches_steps=16,
                arches_validation_steps=6,
                arches_members=4,
                arches_validation_members=2,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid ArchesWeatherGen config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
