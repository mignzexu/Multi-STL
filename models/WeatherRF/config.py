import json
from pathlib import Path


ALIASES = {"weather_rf", "weather-rf"}


def stage_name(name):
    if str(name).lower() in {"stage1", "1", "freud", "codec"}:
        return "Stage1"
    if str(name).lower() in {"stage2", "2", "forecast"}:
        return "Stage2"
    raise ValueError("Weather-RF requires -ts Stage1 (FREUD) or -ts Stage2 (forecast).")


class WeatherRF_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {
            "learning_rate": 1e-4,
            "weight_decay": 1e-5,
            "weather_rf_width": 64,
            "weather_rf_heads": 4,
            "weather_rf_depth": 4,
            "weather_rf_steps": 20,
            "weather_rf_validation_steps": 8,
            "weather_rf_members": 4,
            "weather_rf_validation_members": 2,
        }
        if stage == "Stage1":
            config.update(
                weather_rf_patch=4,
                weather_rf_latent_channels=4,
                weather_rf_encoder_depth=2,
                weather_rf_tanh_noise=0.05,
            )
        else:
            config.update(
                weather_rf_codec_project="weather_rf_freud",
                weather_rf_unconditional_probability=0.1,
                weather_rf_latent_scale=1.0,
                weather_rf_decode_steps=10,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid Weather-RF config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
