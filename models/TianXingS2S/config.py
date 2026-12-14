import json
from pathlib import Path


def stage_name(name):
    if str(name).lower() in {"stage1", "1", "codec"}:
        return "Stage1"
    if str(name).lower() in {"stage2", "2", "diffusion"}:
        return "Stage2"
    raise ValueError("TianXing-S2S requires -ts Stage1 (VQ codecs) or -ts Stage2 (diffusion).")


class TianXing_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {"learning_rate": 1e-4}
        if stage == "Stage1":
            config.update(
                tianxing_codec_widths=[32, 64, 64],
                tianxing_codec_layers=2,
                tianxing_codec_groups=8,
                tianxing_codebook_size=1024,
                weight_decay=0.01,
            )
        else:
            config.update(
                tianxing_codec_project="tianxing_vq",
                tianxing_heads=8,
                tianxing_head_dim=128,
                tianxing_interaction_layers=20,
                tianxing_encoder_layers=6,
                tianxing_decoder_layers=10,
                tianxing_checkpoint_blocks=True,
                tianxing_timesteps=1000,
                tianxing_steps=15,
                tianxing_validation_steps=4,
                tianxing_members=4,
                tianxing_validation_members=2,
                weight_decay=0.04,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid TianXing-S2S config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
