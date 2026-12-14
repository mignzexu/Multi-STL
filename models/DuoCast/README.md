# DuoCast WeatherBench 降水预报

前向自检可运行 `python -m models.DuoCast.DuoCast_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

- Stage1 使用现有 gSTA 或 IncepU 像素空间骨干。自动编码器可复用满足网格与标准化要求的 CasCast Stage2 工程。
- Stage2 冻结 Stage1。使用时空傅里叶投影分离频段。低频扩散用一般降水与强降水特征，以及相对首帧和前一帧的逐位置时序注意力作为条件。Stage2 的验证损失优化低频扩散，`val_mse` 和测试照常使用完整降水真值。
- Stage3 恢复 Stage2 并冻结骨干和自动编码器。高频扩散训练与推理均对历史观测和低频采样预报编码，训练目标来自未来降水的高频分量。预测时将解码结果投影到高频后再与低频相加。默认用两个分支各自的扩散损失继续优化，设 `duocast_joint_low=false` 可完全冻结低频分支。高频损失不会反传到低频采样器。
- 来源工程配置和最佳 checkpoint 的摘要会随当前 checkpoint 保存。恢复时需要这些来源工程。训练与独立 CRPS 评估均可用常规项目入口。框架指标使用集合均值。

模型配置类可读取 `models/DuoCast/configs/<阶段>/<配置名>.json`。需要调整来源工程名、频率截止值、物理强降水阈值、扩散步数或模型尺寸时，在对应阶段配置修改。默认截止值以每个网格或时间样本为单位，强降水阈值使用 WeatherBench `tp` 的米单位。

当前是 WeatherBench 适配。低频 U-Net 与高频 Cuboid Transformer 复用项目中已迁移的网络模块。SEVIR 发布权重的网络和潜变量形状对应原项目，可从 `origin/DuoCast` 的独立环境和 `run.py --eval` 入口使用。

[AAAI 论文](https://ojs.aaai.org/index.php/AAAI/article/view/41294) · [公开代码与权重](https://github.com/ph-w2000/DuoCast)
