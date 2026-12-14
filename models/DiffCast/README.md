# DiffCast WeatherBench 残差预报

先训练确定性骨干，再由 DiffCast 加载来源工程配置和最佳 checkpoint。默认冻结骨干并保持 eval，残差阶段的 checkpoint 记录来源权重摘要，并只保存自身的网络状态。训练目标依照论文式 (10)–(12) 重建，训练时用上一段真实残差作为条件，推理时用上一段生成残差。默认每段六帧，数据为 12 个逐小时输入和 12 个逐小时目标。

前向自检可运行 `python -m models.DiffCast.DiffCast_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

来源也可用 `simvp_incepu`。用 `-mc` 读取 `models/DiffCast/configs/<配置名>.json`。可配置来源工程名、片段长度、采样步数和集合成员数。将 `diffcast_freeze_backbone` 设为 `false` 可从来源权重开始联合优化，联合训练的 checkpoint 包含骨干。两个工程应使用相同的数据变量、网格、标准化和训练窗口。

目前入口针对 WeatherBench。官方 SEVIR 雷达数据和 PhyDNet 整体权重另有数据及权重契约。

[论文](https://openaccess.thecvf.com/content/CVPR2024/html/Yu_DiffCast_A_Unified_Framework_via_Residual_Diffusion_for_Precipitation_Nowcasting_CVPR_2024_paper.html) · [官方推理实现](https://github.com/DeminYu98/DiffCast)
