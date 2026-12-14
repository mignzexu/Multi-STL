# CEF 集合预报

连续时效模型保留 Song U-Net、EDM 预条件、时效加权去噪目标、相关噪声采样和逐成员滚动。验证和测试用集合均值走 Multi-STL 的物理量指标和 `val_mse`。完整成员可由 `Model.sample_ensemble` 获取，形状为 `[B, M, T, C, H, W]`。

## Multi-STL 数据训练

可用 `python -m models.CEF.Model` 检查训练梯度和滚动集合输出。

前向自检可运行 `python -m models.CEF.CEF_model`。训练类从模型包导入，由调用方传入现有加载器产生的 `[B,T,C,H,W]` 张量。

本地模型可使用现有 WeatherBench 的表层变量。输入有七个逐小时帧，网络取当前和前六小时状态。地形和陆海掩膜为静态条件，目标为未来 24 个逐小时帧。模型配置类可读取 `models/CEF/configs/<配置名>.json` 调整成员数、采样步数等参数。指定 `cef_residual_std` 可使用按小时、按变量排列的训练集残差标准差进行论文式加权。

## 官方五变量权重

模型目录内的 `evaluate.official_batches` 提供官方权重的集合推理接口。

`best_model.pth` 同目录保留其发布的 `config.json`。NPZ 包含 `history` 和 `target`，形状均为 `[B,T,C,32,64]`，使用 WeatherBench 原生网格顺序和物理量。动态变量顺序为 z500、t850、t2m、u10、v10，`history` 在动态变量之后追加地形、陆海掩膜两通道。帧间隔取对应配置的 `delta_t`，历史末帧为分析时刻。第一张目标帧在一个帧间隔之后。归一化文件与发布模型的数据预处理一致。确定性权重的成员数为 1。

独立评估输出按时效和变量排序的物理量 CRPS，可选逐批导出成员和标签。三个本地训练变量对应新的网络输入输出维度。

[论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) · [官方仓库](https://github.com/martinandrae/Continuous-Ensemble-Forecasting)
