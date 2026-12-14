from .config import SSLDM_ISI_Config, stage_name


def resolve_model(configs):
    from .Model import CodecStage, DiffusionStage

    return CodecStage if stage_name(configs.train_stage) == "Stage1" else DiffusionStage


__all__ = ["SSLDM_ISI_Config", "resolve_model"]
