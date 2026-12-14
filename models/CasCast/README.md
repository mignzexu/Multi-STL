# CasCast 级联降水预报

## WeatherBench 训练

前向自检可运行 `python -m models.CasCast.CasCast_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

Stage1 训练现有像素空间骨干。Stage2 逐帧训练 VAE，默认使用重建与 KL，也可通过 `cascast_disc_weight` 和 `cascast_disc_start` 开启 PatchGAN。Stage2 测试指标衡量重建误差。Stage3 通过来源工程加载并冻结骨干和 VAE。恢复 Stage3 checkpoint 时会核对两份来源工程的配置与权重摘要。

Stage3 保留逐帧粗预报条件和时序汇聚，并按论文加入历史观测交叉注意力。训练从目标降水潜变量学习预测噪声。默认直接编码当前批次，粗预报和观测条件取 VAE 后验均值，训练目标从后验采样。使用 模型配置类可读取 `models/CasCast/configs/<阶段>/<配置名>.json` 调整模型尺寸、采样、成员数、潜变量尺度和来源工程名。三个工程应使用一致的降水变量、空间网格与标准化。

## 公开权重模式

公开的 CasFormer 推理代码使用粗预报潜变量作为条件。此模式保留对应的参数结构和原始方形网格。输入是已完成 SEVIR 预处理、尚未乘扩散尺度的粗预报潜变量，NPZ 键为 `coarse_latents`，形状为 `[B,12,4,48,48]`。提供发布的扩散 checkpoint、自动编码器 checkpoint 和该权重使用的潜变量尺度。

```bash
python -m models.CasCast.official \
  --diffusion /path/to/checkpoint_best.pth --autoencoder /path/to/ckpt.pth \
  --input /path/to/coarse.npz --output /path/to/members.npz \
  --latent-scale 0.6786020398139954 --device cuda:0
```

输出 `members` 的形状为 `[B,M,12,1,384,384]`，数值位于发布 VAE 的解码空间。示例尺度来自公开仓库的 SEVIR 测试代码，实际使用时按所选权重核对。

[论文](https://proceedings.mlr.press/v235/gong24a.html) · [发布代码和权重](https://github.com/OpenEarthLab/CasCast)
