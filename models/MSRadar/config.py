CONFIGS = {
    "default": {
        "patch_size": 2,
        "model_patch_size": [3, 2, 2],
        "window_size": [3, 5, 5],
        "embed_dim": 256,
        "num_heads": 16,
        "depths": 6,
        "attn_drop_rate": 0.0,
        "drop_rate": 0.0,
        "drop_path_rate": 0.1,
        "use_multi_resolution_branch": 0,
        "use_multi_scale_patch_embedding": 0,
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "pct_start": 0.3,
    },
}


class MS_RadarFormer_Config:
    def __init__(self, mc=None):
        mc = mc or "default"
        if mc not in CONFIGS:
            raise ValueError(f"Unknown -mc {mc!r}. Choose from {', '.join(CONFIGS)}")
        self.model_config = CONFIGS[mc].copy()
