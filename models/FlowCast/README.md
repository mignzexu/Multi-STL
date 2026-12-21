# FlowCast · WeatherBench

注册键为 `flowcast`。两阶段模型：Stage1 学习逐帧 KL 自编码器（`diffusers.AutoencoderKL` + PatchGAN），Stage2 冻结 Stage1 最佳权重并在潜空间训练条件速度场（`CuboidTransformerUNet` + CFM）。**做天气预报和比较模型指标请使用 Stage2**；Stage1 的指标衡量重建质量。

## 训练与测试

在项目根目录运行。以下使用 `tp_1s`（5.625°，32×64，过去 12 小时预测未来 12 小时）：

```bash
python main.py --train -mod flowcast -ts Stage1 -ds weatherbench -dc tp_1s -ex flowcast_vae --gpus 0 -b 2 -e 250
python main.py --train -mod flowcast -ts Stage2 -ds weatherbench -dc tp_1s -ex flowcast_tp --gpus 0 -b 1 -e 200
python main.py --test -ex flowcast_tp --gpus 0 -b 1 --save
```

### 配置与 Stage1 来源工程

两阶段的超参数预设均以独立硬编码字典定义在 `models/FlowCast/config.py` 的 `CONFIGS` 中（各阶段均提供 `default` 与 `smoke` 两套完整预设，未传 `-mc` 时默认 `default`，未知 `-mc` 直接报 `ValueError`）：

- Stage2 `default` 默认加载 `work_dirs/flowcast_vae/model/epoch*.ckpt`（`smoke` 默认加载 `flowcast_vae_smoke`）。
- 若 Stage1 工程使用其他名称，直接在 `config.py` 中修改或新增一套完整的 Stage2 `CONFIGS` 预设并修改 `flowcast_codec_project`。
- 来源工程名记录在 Stage2 自己的 `obj_config.json` 中；训练、恢复和测试 Stage2 时都需保留原 Stage1 工程，加载前后会对配置和权重执行 SHA-256 摘要校验，并要求两阶段在变量、网格与数据标准化参数上完全一致。

换用 `tp_2s`、`tp_3s` 或 `wind_1m` 时，两条训练命令一起换 `-dc` 并使用新工程名。模型从 `total_seq`、`img_size` 和 `label_idx` 读取时长、网格和目标变量。对于 `wind_1m` 等多输入单输出配置，VAE 编解码目标变量，速度网络额外通过 `aux_projection` 融合历史辅助变量；超出一个训练窗口时，各成员独立滚动，未预测的辅助变量沿用最后一次观测。

## 阶段划分与多卡层分配

- 顶层 `Model.py` 根据 `-ts` 返回阶段类，`Stage1/Model.py` 与 `Stage2/Model.py` 各自直接继承 `System`。
- 通用工具与只读冻结来源加载器全部自包含在 `models/FlowCast/utils.py` 中，不依赖其他模型目录。
- 两阶段均提供独立的 `layer_p.json`（`Stage1/layer_p.json`、`Stage2/layer_p.json`），支持单进程多卡层分配：
  - `-lp 0`：单卡模式（默认）
  - `-lp 1`：2 卡层分配（`--gpus "0,1"`）
  - `-lp 2`：3 卡层分配（`--gpus "0,1,2"`）
- 两阶段均遵循 Multi-STL 统一规则，按验证集物理量 `val_mse` 选择最佳 checkpoint。

## 采样与复现

- **Stage1**：上游 `diffusers.AutoencoderKL`、逐帧 L1 + KL 损失与预热后的自适应 BatchNorm PatchGAN 损失；生成器与判别器梯度通过 `functional_call` 隔离，在 `on_before_optimizer_step` 中分别按 `flowcast_codec_clip_norm=1.0` 做梯度裁剪。
- **Stage2**：在线编码后验众数（`posterior.mode()`），无需预生成 HDF5。潜变量均值与标准差在训练开始时按上游 `(T, C)` 规约口径由冻结 VAE 估计并写入 checkpoint（默认均匀采样 256 个训练窗口，`flowcast_calibration_windows: 0` 表示使用全部训练窗口）。速度网络来自上游轴向 `CuboidTransformerUNet`（源码在 `Stage2/upstream/`），CFM 桥接噪声 `sigma=0.01`，EMA 衰减 `0.999`，梯度裁剪 `flowcast_grad_clip_norm=1.0`，推理默认 10 步 Euler、测试 8 个成员、验证 1 个成员。
- `model.sample_ensemble(history)` 返回标准化空间的 `[B,M,T,C,H,W]`；`model(history)` 返回成员均值 `[B,T,C,H,W]`。输出包含 `tp` 时，Stage2 在求均值前将每个成员的 `tp` 截断到物理量 `≥ 0`，其余变量与真值保持原值。

## Stage2 集合评估

- `--test` 每个批次只采样一次。逐成员反标准化后，`result.json` 记录框架标准集合均值指标，`ensemble_result.json` 记录各变量按纬度面积加权的经验 CRPS、逐预报步 CRPS 与集合均值 MSE（上游 SEVIR 脚本使用高斯拟合 CRPS，二者口径不同）。
- 数据配置启用 `cvm` 时，额外记录逐时效 CSI、POD、FAR、HSS、最大池化 CSI 与 FSS（默认池化块 16×16，FSS 邻域 1/4/16，无事件时对应 FSS 为 `null`）。
- `--save` 额外写出物理量纲的 `outputs/out_ensemble.npy`（形状 `[N,M,T,C,H,W]`），与 `out_data.npy`、`out_label.json` 逐行对齐。

## 快速检查与回归测试

```bash
# 全量契约 + 原版数值一致性回归测试
python -m pytest models/tests/ -q

# 仅跑 FlowCast 回归与原版一致性测试
python -m pytest models/tests/test_flowcast_parity.py -q
```

小模型冒烟可将两条训练命令改为 `-dc test -mc smoke -e 1`（Stage1 工程名用 `flowcast_vae_smoke`）。

来源：[FlowCast 官方实现](https://github.com/b-rbmp/FlowCast/tree/9ff38742b0b16ae2407893332b6480862d931ff1)，Bernardo Perrone Ribeiro、Jana Faganeli Pucer，ICLR 2026。许可见 [LICENSE](LICENSE)。
