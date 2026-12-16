CONFIGS = {
    "tp_5_625": {
        "reverse_scheduled_sampling": 0,
        "r_sampling_step_1": 25000,
        "r_sampling_step_2": 50000,
        "r_exp_alpha": 5000,
        "scheduled_sampling": 1,
        "sampling_stop_iter": 50000,
        "sampling_start_value": 1.0,
        "sampling_changing_rate": 2e-05,
        "num_hidden": "128,128,128,128",
        "filter_size": 5,
        "stride": 1,
        "patch_size": 2,
        "layer_norm": 0,
        "learning_rate": 0.0005,
        "optimizer": "adam",
        "weight_decay": 0.0,
        "filter_bias_and_bn": False,
        "opt_eps": None,
        "opt_betas": None,
        "momentum": 0.9,
        "scheduler": "cosine",
        "lr_min": 1e-06,
        "warmup_lr_init": 1e-05,
        "warmup_epoch": 0,
        "k_decay": 1.0,
        "final_div_factor": 10000.0,
        "decay_epoch": 100,
        "decay_rate": 0.1,
    },
}


class E3DLSTM_Config:
    def __init__(self, mc=None):
        mc = mc or "tp_5_625"
        if mc not in CONFIGS:
            raise ValueError(f"Unknown -mc {mc!r}. Choose from {', '.join(CONFIGS)}")
        self.model_config = CONFIGS[mc].copy()
