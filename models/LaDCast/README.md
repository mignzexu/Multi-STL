# LaDCast WeatherBench 表层集合预报

前向自检可运行 `python -m models.LaDCast.LaDCast_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

可按现有 WeatherBench 张量的时长和变量配置历史及预报窗口。地形和海陆掩膜由模型的静态变量选项控制。

- Stage1 用球面卷积 DCAE 逐帧压缩和重建。训练损失按纬度加权，Stage1 的框架指标只统计动态变量的重建。
- Stage2 严格加载并冻结 DCAE。保留 LaDCast 条件双流 Transformer 和 GeoRoPE，训练采用 EDM 预条件与加权目标，采样采用 EDM DPM-Solver。滚动在潜空间独立进行，末尾解码成集合成员。
- 模型配置类可读取 `models/LaDCast/configs/<阶段>/<配置名>.json`。两阶段需共享网格、变量和标准化。Stage2 checkpoint 恢复时校验来源配置和权重的摘要。

`upstream/` 保留作者网络的许可和来源，局部兼容服务器已有的 diffusers 0.30.3。此配置从零学习表层天气场。论文发布权重对应完整 ERA5 多层变量、原始网格和潜变量归一化，原配置还可加入日历条件。

[LaDCast 论文](https://arxiv.org/abs/2506.09193) · [作者仓库](https://github.com/tonyzyl/ladcast)
