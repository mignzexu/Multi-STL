import json
from pathlib import Path


class CEF_Config:
    def __init__(self, name=None):
        self.model_config = {
            "cef_variant": "continuous",
            "cef_filters": 32,
            "cef_frame_hours": 1,
            "cef_history_hours": 6,
            "cef_direct_hours": 24,
            "cef_train_lead_stride": 1,
            "cef_static_variables": ["orography", "lsm"],
            "cef_residual_std": None,
            "cef_members": 10,
            "cef_validation_members": 2,
            "cef_sampling_steps": 20,
            "cef_validation_steps": 4,
            "cef_alpha": 1.0,
            "learning_rate": 5e-4,
            "weight_decay": 0.1,
            "lr_min": 1e-6,
        }
        if name in (None, "default"):
            return
        if not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid CEF config name {name!r}")
        path = Path(__file__).parent / "configs" / f"{name}.json"
        with path.open(encoding="utf-8") as handle:
            self.model_config.update(json.load(handle))
