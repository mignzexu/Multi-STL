# LaDCast

注册键为 `ladcast`。两阶段潜空间扩散模型：Stage1 训练球面卷积深度压缩自编码器（`AutoencoderDC` + `SphereConv2d`），Stage2 冻结 Stage1 最佳权重并在潜空间训练带 GeoRoPE 的 3D 双流/单流条件扩散 Transformer（`LaDCastTransformer3DModel` + EDM）。

## 数据集自动适配

模型自动根据数据集配置的 `in_category`、`out_category`、`label_idx`、`img_size` 和 `total_seq` 调整输入输出通道与静态场数量：

- `ladcast_static_variables: None`（默认）时，自动将 `in_category` 中非 `out_category` 的已知静态地形/海陆变量（如 `orography`、`lsm`、`terrain` 等）计为静态场；支持单变量（如 `tp_1s`、`test`）、多变量（如 `wind_1m`、`cef`）以及完整 ERA5 配置，并按 `label_idx` 精准切片目标输出通道（不要求 `label_idx[0] == 0`）。
- 网格高宽需能被 DCAE 空间压缩倍率 `2 ** (len(widths) - 1)` 整除（4 级为 8 倍，3 级为 4 倍），且潜网格高度满足 `SphereConv2d` 多尺度卷积核要求（4 级 `qkv_multiscales=[5]` 建议网格 `≥ 32×32`）。

## 配置预设（`config.py`）

两阶段超参数以独立硬编码字典定义在 `models/LaDCast/config.py` 的 `CONFIGS` 中（未传 `-mc` 默认 `default`，非法 `-mc` 报 `ValueError`）：

- **Stage1（DCAE）**：
  - `default`：对齐原版 `DC_AE_84_pretrain.yaml`（`[252, 504, 504, 1008]`、4 层/块、前两级 `ResBlock` + 后两级 `EfficientViTBlock`、84 潜通道、纬度加权相对 `LpLoss`、`PowerEMA(0.9999)`、`warmup=1000` cosine 调度、梯度裁剪 `1.0`）
  - `compact`：轻量单卡配置（`[32, 64, 64, 128]`、2 层/块、8 潜通道）
  - `smoke`：极小冒烟配置（`[8, 16, 16, 16]`、1 层/块、4 潜通道）
- **Stage2（Latent EDM）**：
  - `default`：对齐原版 `ladcast_375M.yaml`（12 heads × 128 dim、`rope_dims=[16, 56, 56]`、`rope_theta=256.0`、`2` 双流 + `4` 单流 + `1` refiner 层、通道级潜变量自动归一化至 `sigma_data=0.5`、`Karras_sigmas_lognormal` 噪声采样、`edm` 二阶 Heun 采样器 / 可选 `dpm`、`PowerEMA(0.9999)`、`warmup=1000` cosine 调度、梯度裁剪 `1.0`）
  - `compact`：轻量单卡配置（4 heads × 32 dim，默认加载 `ladcast_dcae_compact`）
  - `smoke`：极小冒烟配置（2 heads × 16 dim，默认加载 `ladcast_dcae_smoke`）

## 训练与测试示例（WeatherBench）

```bash
python main.py --train -mod ladcast -ts Stage1 -mc compact -ds weatherbench -dc wind_1m -ex ladcast_dcae_compact --gpus 0 -b 4 -e 50
python main.py --train -mod ladcast -ts Stage2 -mc compact -ds weatherbench -dc wind_1m -ex ladcast_wind --gpus 0 -b 2 -e 50
python main.py --test -ex ladcast_wind --gpus 0 -b 2 --save
```

## 多卡层分配（`LayerParallel`）

- `Stage1/layer_p.json`：`0` 单卡、`1` 双卡（编解码分离，EMA 对称）、`2` 三卡（编码器 + 解码器前后半段）。
- `Stage2/layer_p.json`：`0` 单卡、`1` 双卡（冻结 DCAE+双流块 vs 单流块+输出头）、`2` 三卡（冻结 DCAE / 双流块 / 单流块+输出头）。

## 回归与原版一致性测试

```bash
python -m pytest models/tests/test_ladcast_parity.py -q
python -m models.LaDCast.LaDCast_model
```

[LaDCast 论文](https://arxiv.org/abs/2506.09193) · [作者仓库](https://github.com/tonyzyl/ladcast)
