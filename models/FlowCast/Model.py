"""Choose the current FlowCast stage; Stage2 resolves its own codec dependency."""

from .config import stage_name


def resolve_model(configs):
    if stage_name(configs.train_stage) == "Stage1":
        from .Stage1.Model import Model
    else:
        from .Stage2.Model import Model
    return Model


def __getattr__(name):
    # Keep the previous import paths without loading Stage2 for Stage1 training.
    if name == "CodecStage":
        from .Stage1.Model import Model
    elif name == "ForecastStage":
        from .Stage2.Model import Model
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return Model
