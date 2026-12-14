import json
from pathlib import Path


def stage_name(stage):
    stages = {"1": "Stage1", "stage1": "Stage1", "2": "Stage2", "stage2": "Stage2"}
    try:
        return stages[str(stage).lower()]
    except KeyError:
        raise ValueError("FlowCast requires -ts Stage1 (autoencoder) or Stage2 (forecast)") from None


class FlowCast_Config:
    def __init__(self, name=None, stage="Stage1"):
        stage = stage_name(stage)
        root = Path(__file__).parent / "configs" / stage
        paths = [root / "default.json"]
        if name not in (None, "default"):
            override = Path(name)
            paths.append(override if override.suffix == ".json" else root / f"{name}.json")
        options = {}
        for path in paths:
            with path.open(encoding="utf-8") as stream:
                options.update(json.load(stream))
        options["train_stage"] = stage
        self.model_config = options
