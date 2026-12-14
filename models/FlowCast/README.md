# FlowCast · WeatherBench

注册键为 `flowcast`。两阶段都从 WeatherBench 训练：Stage1 学习逐帧 KL 自编码器，Stage2 冻结其最佳权重，在潜空间训练条件速度场。**做天气预报和比较模型指标请使用 Stage2**；Stage1 的指标衡量重建质量。

## 训练与测试

在项目根目录运行。以下使用 `tp_1s`（5.625°，32×64，过去 12 小时预测未来 12 小时）：

```bash
python main.py --train -mod flowcast -ts Stage1 -ds weatherbench -dc tp_1s -ex flowcast_vae --gpus 0 -b 2 -e 250
python main.py --train -mod flowcast -ts Stage2 -ds weatherbench -dc tp_1s -ex flowcast_tp --gpus 0 -b 1 -e 200
python main.py --test -ex flowcast_tp --gpus 0 -b 1 --save
```

Stage2 默认加载 `work_dirs/flowcast_vae/model/epoch*.ckpt`。若 Stage1 工程另取了名字，Stage2 的 `-mc` 可以传入一个 JSON 文件路径，例如文件内容为 `{"flowcast_codec_project": "my_tp_vae"}`。来源工程名记录在 Stage2 自己的 `obj_config.json` 中，每个工程可独立指定，批处理与测试无需交互。训练、恢复和测试 Stage2 时都要保留该 Stage1 工程；配置与权重均按摘要校验。两阶段使用相同的变量、网格和数据标准化参数。

换用 `tp_2s`、`tp_3s` 或 `wind_1m` 时，两条训练命令一起换 `-dc` 并使用新的工程名。模型从 `total_seq`、`img_size` 和 `label_idx` 读取时长、网格和目标变量。对于 `wind_1m` 这类多输入单输出配置，VAE 编解码风速，速度网络额外接收历史云量、气温和地形；超出一个训练窗口时，各成员独立滚动，未预测的辅助变量沿用最后一次观测。

## 阶段划分

顶层 `Model.py` 根据 `-ts` 返回训练类。`Stage1/Model.py`、`Stage2/Model.py` 各自直接继承 `System`，使用该阶段的纯网络与优化器；默认超参数分别在 `configs/Stage1/default.json` 和 `configs/Stage2/default.json`。Stage2 通过公共冻结加载器只重建 Stage1 的纯 VAE，其参数始终保持冻结和 `eval()`。Stage2 checkpoint 保存自己的速度网络、EMA、潜变量统计量和来源摘要；恢复时从原 Stage1 工程补齐 VAE 状态，再严格加载。

两阶段都沿用 Multi-STL 的验证集 `val_mse` 选择最佳权重。Stage2 的集合 CRPS 用于测试；上游 SEVIR 配置则以 `partial_csi_m` 选择权重。

## 采样与复现

- Stage1 使用上游 `diffusers.AutoencoderKL`、逐帧 L1 + KL 和预热后的自适应 PatchGAN 损失。在 Multi-STL 中生成器与判别器的梯度分开，用相同超参的 AdamW 一起更新。
- Stage2 在线编码后验众数，不需要预生成 HDF5。潜变量统计只在训练开始时用冻结 VAE 估计并写入 checkpoint；默认均匀选取 256 个训练窗口，`flowcast_calibration_windows: 0` 表示使用全部窗口。气象场本身由 WeatherBench 加载器标准化，不做 SEVIR 的 `/255` 或雷达强度裁剪。
- 速度网络来自上游轴向 Cuboid Transformer U-Net，源码在 `Stage2/upstream/`。CFM 从独立高斯噪声出发，在连续时间学习目标潜变量与起点的差，桥接噪声 `sigma=0.01`。推理用 EMA 权重，默认 10 步 Euler、测试 8 个成员，验证用 1 个成员。
- `model.sample_ensemble(history)` 返回标准化空间的 `[B,M,T,C,H,W]`；`model(history)` 返回成员均值 `[B,T,C,H,W]`。Stage2 在求均值前把每个成员的 `tp` 限制在物理量 `≥ 0`，其它变量和真值保持原值。模型缺省接口仍使用标准化单位。

## Stage2 集合评估

`--test` 每个批次只采样一次。逐成员反标准化后，`result.json` 继续记录原有的集合均值指标；`ensemble_result.json` 记录每个变量的经验 CRPS（按纬度面积加权），以及逐预报步的 CRPS 和集合均值 MSE。这里用实际成员的经验分布计算 CRPS，上游 SEVIR 脚本使用的是高斯拟合；两个口径的数值不能直接对比。

数据配置启用 `cvm` 时，还记录逐时效 CSI、POD、FAR、HSS、最大池化 CSI 和 FSS。阈值取自 WeatherBench 数据配置，默认池化块为 16×16 格点，FSS 邻域为 1、4、16 格点；`*_by_lead` 的第一维是预报步，第二维（若有）与 `thresholds` 顺序一致。某时效无任何预报或观测事件时，对应 FSS 为 `null`。

`--save` 额外写出物理量纲的 `outputs/out_ensemble.npy`，形状为 `[N,M,T,C,H,W]`，与 `out_data.npy`、`out_label.json` 逐行对应；多卡时同样使用 `_rank{r}` 后缀。成员文件只保存框架抽中的样本，但指标使用所有被测试的样本。

快速检查可将两条训练命令改为 `-dc test -mc smoke -e 1`，Stage1 工程名用 `flowcast_vae_smoke`。该配置缩小网络，每阶段只跑 2 个训练批次和 1 个验证批次。回归测试：`python -m pytest models/FlowCast/test_flowcast.py models/tests/ -q`。

来源：[FlowCast 官方实现](https://github.com/b-rbmp/FlowCast/tree/9ff38742b0b16ae2407893332b6480862d931ff1)，Bernardo Perrone Ribeiro、Jana Faganeli Pucer，ICLR 2026。许可见 [LICENSE](LICENSE)。
