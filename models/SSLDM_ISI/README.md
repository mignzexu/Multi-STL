# SSLDM-ISI WeatherBench 降水预报

前向自检可运行 `python -m models.SSLDM_ISI.SSLDM_ISI_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

Stage1 使用逐帧 VAE。在重建和 KL 损失上增加两项 WeatherBench 监督。强度项比较物理降水量在多个阈值的平滑超越掩膜，结构项比较两个空间方向的降水梯度。Stage1 的测试衡量已知降水帧的重建质量。

Stage2 恢复并冻结 Stage1。降噪器融合历史观测的像素下采样特征与 VAE 潜变量。时空转换块使用时序移位卷积残差，并串联空间、时间和空间注意力。训练预测扩散速度，推理用 DDIM 生成成员。框架指标使用成员均值，独立入口保留成员并计算 CRPS。

模型配置类可读取 `models/SSLDM_ISI/configs/<阶段>/<配置名>.json`。两个阶段应使用同一空间网格和标准化。Stage2 checkpoint 会核对来源工程配置和权重摘要，恢复时需要原 Stage1 工程。

当前是按公开结构重建的 WeatherBench 单变量版本。强度和结构损失是本地训练定义，原版雷达 VAE 与扩散权重输出尚待对照。作者发布的独立代码和权重说明在原仓库。

[IEEE TGRS 论文](https://doi.org/10.1109/TGRS.2024.3444789) · [作者仓库](https://github.com/ybu-lxd/SISLDM-ISI)
