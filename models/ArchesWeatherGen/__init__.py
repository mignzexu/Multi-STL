from .config import Arches_Config, stage_name


def resolve_model(configs):
    from .Model import ForecastStage, ResidualStage

    return ForecastStage if stage_name(configs.train_stage) == "Stage1" else ResidualStage


__all__ = ["Arches_Config", "resolve_model"]
