# CEF 连续时效集合预报

Continuous Ensemble Forecasting（ICLR 2025）的 Multi-STL 自包含移植实现：完整保留 Song U-Net（经度循环填充与抗混叠重采样）、EDM 预条件、逐样本随机提前期采样、纬度面积加权去噪损失（与原仓库 `WGCLoss`/`WMSELoss` 对齐）、确定性 Heun / 随机 EDM 采样器、算法 2 相关噪声与逐成员滚动推理，以及 `LinearLR`（步级 warmup）+ `CosineAnnealingLR`（轮级余弦退火）组合调度。

验证与测试通过集合均值接入 Multi-STL 统一物理量指标与 `val_mse` 最优权重选择；完整集合成员可通过 `Model.sample_ensemble` 获取（形状 `[B, M, T, C, H, W]`）。

## 预置模型配置（`-mc`）

`models/CEF/config.py` 中 `CONFIGS` 完整硬编码了全部独立方案：
- **默认 `-mc` 为 `weatherbench_auto`**（开启 `cef_adapt_to_dataset=True` 与 `cef_auto_residual_std=True`）：模型初始化时通过 `models/CEF/utils.py::resolve_cef_runtime` 自动按 WeatherBench 具体 `-dc` 参数动态适配逐小时帧间隔、历史/直推/滚动时效与存在的静态场（适配 `cef`、`test`、`t2m_single`、`tcc_single`、`tp_1s/2s/3s`、`wind_1s/3s`），并在训练开始前自动抽样统计训练集残差标准差。
- **官方原论文严格档位**（均设 `cef_adapt_to_dataset=False`，严格锁定原仓库 `configs/train/*.json` 超参，不做隐式改写）：

| `-mc` 名称 | 变体 | `adapt_to_dataset` | `frame / history / direct / iter` (h) | 静态变量 | 采样器 / 成员数 | 适用场景 |
|---|---|---|---|---|---|---|
| `weatherbench_auto`（默认） | `continuous` | `True` | 按 `-dc` 自动适配（1h 基准） | 按 `-dc` 自动匹配 | `heun` / `10` | 通用适配 WeatherBench 各类 `-dc` |
| `continuous_24_6h` | `continuous` | `False` | `6 / 6 / 24 / 24`（`2→4` 帧） | `orography, lsm` | `heun` / `10` | 原论文 6h 连续主配置 |
| `continuous_24_1h` | `continuous` | `False` | `1 / 24 / 24 / 24`（`25→24` 帧） | `orography, lsm` | `heun` / `10` | 原论文 1h 连续配置 |
| `iterative_6h` | `autoregressive` | `False` | `6 / 6 / 6 / 6`（`2→1` 帧） | `orography, lsm` | `heun` / `50` | 6 小时迭代扩散 |
| `iterative_6h_edm` | `autoregressive` | `False` | `6 / 6 / 6 / 6`（`2→1` 帧） | `orography, lsm` | `edm` / `50` | 6 小时随机 EDM 迭代扩散 |
| `iterative_1h` | `autoregressive` | `False` | `1 / 1 / 1 / 1`（`2→1` 帧） | `orography, lsm` | `heun` / `10` | 1 小时迭代扩散 |
| `iterative_24h` | `autoregressive` | `False` | `24 / 24 / 24 / 24`（`2→1` 帧） | `orography, lsm` | `heun` / `10` | 24 小时迭代扩散 |
| `deterministic_6h` | `deterministic` | `False` | `6 / 6 / 6 / 6`（`2→1` 帧） | `orography, lsm` | `heun` / `1` | 6 小时确定性基线 |
| `weather_12_1h` | `continuous` | `False` | `1 / 6 / 12 / 12`（`7→12` 帧） | 无 | `heun` / `10` | 固定 `12→12` 无静态场配置 |

## 关键配置开关说明

- `cef_adapt_to_dataset`（`bool`）：**仅限 WeatherBench 全球格点使用**。为 `True` 时在 `Model.get_model()` 初始化阶段调用 `utils.resolve_cef_runtime` 根据具体 WeatherBench 数据配置动态调整时间步与静态变量（传入 `SDweather` 等非 WeatherBench 数据集时直接报错提示）；为 `False` 时严格校验固定超参。
- `cef_auto_residual_std`（`bool`）与 `cef_residual_std_max_batches`（`int`，默认 `64`）：当未手动提供 `cef_residual_std` 且该开关为 `True` 时，在 `on_train_start()` 自动扫描最多 `cef_residual_std_max_batches` 个训练 batch 计算标准化残差标准差（与原仓库 `create_dataset.py` 公式一致），随 checkpoint 元数据保存与恢复；设为 `False` 则关闭自动统计（各提前期/变量等权）。

## 训练、测试与多卡分层示例

```bash
# 默认 weatherbench_auto 自动适配不同 WeatherBench 数据配置（cef / t2m_single / tp_1s / wind_1s 等）
python main.py --train -ex cef_wb -mod cef -ds weatherbench -dc cef -b 4 -e 50 --gpus "0" --num_workers 0
python main.py --train -ex cef_t2m -mod cef -ds weatherbench -dc t2m_single -b 4 -e 50 --gpus "0" --num_workers 0

# 2 卡 LayerParallel 分层训练（读取 models/CEF/layer_p.json，适用于 32x64 网格）
python main.py --train -ex cef_wb_2gpu -mod cef -ds weatherbench -dc cef -b 4 -e 50 --gpus "0,1" -lp 1 --num_workers 0

# 测试（按 val_mse 最优权重推理）
python main.py --test -ex cef_wb -b 4 --gpus "0" --num_workers 0 --save

# 无数据集自检
python -m models.CEF.CEF_model
python -m models.CEF.Model
python -m pytest models/tests/test_cef_parity.py -q
```

## 官方五变量权重兼容

`models/CEF/evaluate.py` 中的 `official_batches` 支持以 `strict=True` 加载原仓库发布的 `best_model.pth`（五动态变量 `z500, t850, t2m, u10, v10` + 静态场 `orography, lsm`，网格 `32×64`）。

[论文](https://proceedings.iclr.cc/paper_files/paper/2025/hash/424403b4d2553f16d8ad11635a8214b3-Abstract-Conference.html) · [官方仓库](https://github.com/martinandrae/Continuous-Ensemble-Forecasting)
