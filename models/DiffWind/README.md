# DiffWind WeatherBench 10 米风速集合预报

前向自检可运行 `python -m models.DiffWind.DiffWind_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

可用 WeatherBench 现有 `wind_1s` 或 `wind_3s` 配置提供 `w10`。该变量按原加载器的阵风口径处理，扩散阶段与骨干使用同一数据配置。

第一阶段使用 Multi-STL 已有的 gSTA 或 IncepU。第二阶段冻结骨干，以其未来风速作为扩散条件，学习误差 `骨干预报 - 真实风速`。误差 U-Net 预测干净误差，使用余弦扩散日程和信噪比加权损失。DDIM 抽样后从骨干预报减去误差，最终风速按物理零值截断。`sample_ensemble()` 保留完整集合成员。

模型配置类可读取 `models/DiffWind/configs/<配置名>.json`。扩散 checkpoint 保存并核验来源工程的配置和最佳权重摘要。

WeatherBench 路径以本项目骨干取代论文的 SIVA。独立实现的 U-Net 与论文归档中的网络保持同名参数结构。用于核对的代码归档由 Yanwei Zhu 发布，采用 CC BY 4.0。

[GMD 论文](https://gmd.copernicus.org/articles/19/7835/2026/) · [Zenodo 代码归档](https://doi.org/10.5281/zenodo.19673042)
