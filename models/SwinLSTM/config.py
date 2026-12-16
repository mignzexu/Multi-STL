CONFIGS = {
    "tp_5_625": {
        "depths_downsample": "2,6",
        "depths_upsample": "6,2",
        "num_heads": "4,8",
        "patch_size": 2,
        "window_size": 4,
        "embed_dim": 128,
        "learning_rate": 0.0001,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "filter_bias_and_bn": False,
        "opt_eps": None,
        "opt_betas": None,
        "momentum": 0.9,
        "scheduler": "onecycle",
        "lr_min": 1e-06,
        "warmup_lr_init": 1e-05,
        "warmup_epoch": 0,
        "k_decay": 1.0,
        "final_div_factor": 10000.0,
        "decay_epoch": 100,
        "decay_rate": 0.1,
    },
}


class SwinLSTM_Config:
    def __init__(self, mc=None):
        mc = mc or "tp_5_625"
        if mc not in CONFIGS:
            raise ValueError(f"Unknown -mc {mc!r}. Choose from {', '.join(CONFIGS)}")
        self.model_config = CONFIGS[mc].copy()
