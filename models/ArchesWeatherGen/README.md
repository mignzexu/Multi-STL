# ArchesWeatherGen WeatherBench 表层预报

前向自检可运行 `python -m models.ArchesWeatherGen.Arches_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

模型接收两帧历史并训练一步预报。通道和静态场按模型配置传入，各集合成员独立滚动。

Stage1 使用两尺度地球窗口 Transformer 预测相对于当前状态的增量。窗口保留纬度相关的位置偏置和经度周期性。Stage2 冻结 Stage1，条件包括两帧历史和骨干预报。生成模型学习下一帧相对于骨干的残差，用流匹配采样后加回骨干预报。恢复 Stage2 时核验 Stage1 配置与最佳 checkpoint 的摘要。

模型配置类可读取 `models/ArchesWeatherGen/configs/<阶段>/<配置名>.json`。两阶段必须使用相同的数据变量、标准化、网格和步长。

这里是单层 WeatherBench 适配，使用现有表层变量重新训练。原版的多气压层交互、气候时间条件与 1.5° 预训练权重对应完整 ERA5 输入。

[Science Advances 论文](https://www.science.org/doi/10.1126/sciadv.adx2372) · [作者代码与权重](https://github.com/INRIA/geoarches)
