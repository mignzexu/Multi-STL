from .config import CasCast_Config, stage_name


def resolve_model(configs):
    if stage_name(configs.train_stage) == "Stage2":
        from .Autoencoder import Model
    else:
        from .Model import Model
    return Model


__all__ = ["CasCast_Config", "resolve_model"]
