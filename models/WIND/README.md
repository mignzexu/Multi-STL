# WIND WeatherBench 表层预报

前向自检可运行 `python -m models.WIND.WIND_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

模型使用 WeatherBench 表层张量。训练将历史和未来拼成完整视频，各帧独立加噪，由含 3D RoPE 的两尺度 U-ViT 重建干净视频。天气变量没有额外的预报条件，地形、海陆掩膜和地理坐标用于定位。

预报把未知未来作为补全区域。每次去噪前以真实观测替换已知位置，整帧观测的噪声时间设为零。随后用 rectified 日程的 DDIM 采样补全未来。集合成员分别滚动，框架使用均值，`sample_ensemble()` 输出成员，可用 `models.WIND.utils.ensemble_crps` 计算 CRPS。

`model.sample_inpaint(observations, mask, static, steps, generator)` 可直接对训练窗口里的任意布尔观测掩码补全。输入形状是 `[B,T,C,H,W]`，掩码需可广播到同一形状，`static` 是 `[B,1,C_static,H,W]`。模型配置类可读取 `models/WIND/configs/<配置名>.json`。

当前是按论文独立实现的表层适配。采用较小的 U-ViT 和本项目的网格，覆盖预报与精确观测掩码补全。官方多气压层权重及其他反问题算子对应作者环境。

[WIND 论文](https://arxiv.org/abs/2602.03924) · [作者项目页](https://ml.jku.at/research/WIND/)
