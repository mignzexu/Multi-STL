CONFIGS = {
    "tp_5_625": {
        "downsample_setting": "2,2,2",
        "hid_S": 32,
        "hid_T": 192,
        "rrdb_encoder_num": 2,
        "rrdb_decoder_num": 2,
        "rrdb_enhance_num": 2,
        "use_direct_predictor": True,
        "learning_rate": 0.001,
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


class MMVP_Config:
    def __init__(self, mc=None):
        mc = mc or "tp_5_625"
        if mc not in CONFIGS:
            raise ValueError(f"Unknown -mc {mc!r}. Choose from {', '.join(CONFIGS)}")
        self.model_config = CONFIGS[mc].copy()
