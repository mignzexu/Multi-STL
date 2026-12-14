from .config import DuoCast_Config, stage_name


def resolve_model(configs):
    from .Model import HighStage, LowStage

    return LowStage if stage_name(configs.train_stage) == "Stage2" else HighStage


__all__ = ["DuoCast_Config", "resolve_model"]
