from .config import WeatherRF_Config, stage_name


def resolve_model(configs):
    from .Model import CodecStage, ForecastStage

    return CodecStage if stage_name(configs.train_stage) == "Stage1" else ForecastStage


__all__ = ["WeatherRF_Config", "resolve_model"]
