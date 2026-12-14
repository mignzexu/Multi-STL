# Weather-RF WeatherBench 降水预报

前向自检可运行 `python -m models.WeatherRF.WeatherRF_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

- Stage1 训练 FREUD。Transformer 对每一帧独立编码，训练时用 `tanh` 和高斯扰动正则化潜变量。解码器用空间与时间注意力联合预测像素空间流速。相同潜变量可由不同初始噪声得到多份重建。该阶段的测试衡量已知帧重建。
- Stage2 冻结 FREUD，在潜空间用随机已知帧掩码训练。流匹配损失只在掩码外计算。预报时只输入观测帧，积分过程中固定观测潜变量，随后用冻结的解码器生成像素成员。
- `model.sample_block(history, steps, observed=mask)` 支持历史缺测，其中 `mask` 是 `[B,T]` 布尔张量。常规框架调用默认使用整段历史。框架指标使用集合均值，独立入口可保存各成员并计算 CRPS。

模型配置类可读取 `models/WeatherRF/configs/<阶段>/<配置名>.json`。来源工程需要匹配网格与标准化，FREUD 的序列容量需覆盖预报阶段的历史和未来帧。恢复 Stage2 时核验原来源工程的配置和最佳 checkpoint 摘要。

当前版本是根据论文独立实现的 WeatherBench 适配。用定长网格的空间和时间分离注意力实现两个阶段，适配本项目的 PyTorch 环境。SEVIR 发布权重对应作者的 Transformer 和独立环境，原权重验证留在原项目。

[CVPR 论文与项目页](https://compvis.github.io/weather-rf/) · [作者代码](https://github.com/CompVis/weather-rf) · [发布权重](https://huggingface.co/CompVis/weather-rf)
