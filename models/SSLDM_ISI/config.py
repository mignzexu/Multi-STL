import json
from pathlib import Path


ALIASES = {"ssldm_isi", "sisldm_isi"}


def stage_name(name):
    if str(name).lower() in {"stage1", "1", "codec"}:
        return "Stage1"
    if str(name).lower() in {"stage2", "2", "diffusion"}:
        return "Stage2"
    raise ValueError("SSLDM-ISI requires -ts Stage1 (codec) or -ts Stage2 (diffusion).")


class SSLDM_ISI_Config:
    def __init__(self, name, stage):
        stage = stage_name(stage)
        config = {"learning_rate": 1e-4, "weight_decay": 1e-5}
        if stage == "Stage1":
            config.update(
                ssldm_vae_widths=[32, 64, 64],
                ssldm_vae_groups=8,
                ssldm_vae_layers=2,
                ssldm_latent_channels=4,
                ssldm_kl_weight=1e-6,
                ssldm_rain_thresholds=[0.00001, 0.0001, 0.0005],
                ssldm_intensity_weight=0.25,
                ssldm_structure_weight=0.25,
            )
        else:
            config.update(
                ssldm_codec_project="ssldm_isi_codec",
                ssldm_width=32,
                ssldm_heads=4,
                ssldm_levels=2,
                ssldm_latent_scale=1.0,
                ssldm_timesteps=1000,
                ssldm_steps=20,
                ssldm_members=4,
                ssldm_validation_steps=8,
                ssldm_validation_members=2,
            )
        if name not in (None, "default"):
            if not name.replace("_", "").isalnum():
                raise ValueError(f"Invalid SSLDM-ISI config name {name!r}")
            path = Path(__file__).parent / "configs" / stage / f"{name}.json"
            with path.open(encoding="utf-8") as stream:
                config.update(json.load(stream))
        config["train_stage"] = stage
        self.model_config = config
