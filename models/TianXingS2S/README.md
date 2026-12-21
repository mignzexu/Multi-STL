# TianXing-S2S

注册键为 `tianxing_s2s`。两阶段模型：Stage1 训练分组 VQ-VAE（`CodecBank`），Stage2 冻结 Stage1 权重，在潜空间训练大气-边界层双向最优传输（OTB + Sinkhorn）耦合扩散去噪器（`Diffusion_Model` + `UniPCMultistepScheduler`）。

## 智能通道与数据集适配

`schema.py` 中的 `resolve_channel_schema` 会根据数据集配置自动识别并选择通道方案（由配置项 `tianxing_adapt_to_dataset` 控制，默认开启）：

| 模式 | 触发条件 | Stage1 VQ 分组 | Stage2 扩散流 | 日历条件 |
|---|---|---|---|---|
| **原生物理场** (`native_fields`) | `in_category == FIELD_NAMES`（81 通道） | 原版 12 组 VQ（48 大气 + 16 边界潜通道） | 48 大气 + 16 边界，输出 71 发布通道 | 必需 `[B,T,2]` `calendar` |
| **原生潜空间** (`native_latent`) | `in_category == LATENT_NAMES`（64 通道） | 跳过 Stage1 | 48 大气 + 16 边界，输出 64 潜通道 | 必需 `[B,T,2]` `calendar` |
| **多变量自适应** (`adaptive`) | 同时含大气变量与边界变量（如 `wind_1m`、`cef` 的 `orography`/`lsm`/`terrain`） | 自动拆为 `atm` 与 `bound` 两组 VQ（默认 6 + 2 潜通道） | 大气与边界双流 OTB 耦合，输出 `out_category` | 可选（无则用零日历条件） |
| **单变量/单球层自适应** (`adaptive`) | 单变量或全大气变量（如 `tp_1s`、`test`、`SDweather`） | 单组 `main` VQ（默认 8 潜通道 = 6 + 2） | 双流 OTB 耦合，输出 `out_category` | 可选（无则用零日历条件） |

多帧数据集窗口（如 `total_seq=[12, 12]` 或 `[18, 18]`）在 Stage2 训练时从窗口内随机采样连续 3 帧 `(2历史 -> 1目标)` 转移三元组，验证和测试时从最后 2 帧历史按 UniPC 自回归滚动预测全部 `test_seq` 步。

## 配置预设（`config.py`）

两阶段配置均以独立硬编码字典定义在 `models/TianXingS2S/config.py` 的 `CONFIGS` 中（未传 `-mc` 默认 `default`，非法 `-mc` 报 `ValueError`）：

- **Stage1**：
  - `default`：严格对齐原版论文 `config.py`（`[256, 512, 512]`、4 层/块、码本 `1572864`、`CosineAnnealingLR(eta_min=5e-6)`）
  - `compact`：轻量实用配置（`[32, 64, 64]`、2 层/块、码本 `1024`），适合 WeatherBench / 单卡训练
  - `smoke`：极小冒烟配置（`[8, 8, 8]`、1 层/块、码本 `8`）
- **Stage2**：
  - `default`：严格对齐原版论文扩散结构（8 heads × 128 dim、6 编码层 / 20 OTB 交互层 / 10 解码层、15 步 UniPC、`AdamW(betas=(0.9, 0.95), wd=0.04)` + `warmup=1500` cosine 调度）
  - `compact`：轻量扩散配置（4 heads × 64 dim、2/4/2 层，默认加载 `tianxing_vq_compact`）
  - `smoke`：极小冒烟配置（2 heads × 8 dim、1/1/1 层，默认加载 `tianxing_vq_smoke`）

## 训练与测试示例（WeatherBench）

```bash
# 轻量配置示例（tp_1s 或 wind_1m）
python main.py --train -mod tianxing_s2s -ts Stage1 -mc compact -ds weatherbench -dc tp_1s -ex tianxing_vq_compact --gpus 0 -b 4 -e 100
python main.py --train -mod tianxing_s2s -ts Stage2 -mc compact -ds weatherbench -dc tp_1s -ex tianxing_tp --gpus 0 -b 2 -e 100
python main.py --test -ex tianxing_tp --gpus 0 -b 2 --save
```

## 多卡层分配（`LayerParallel`）

- `Stage1/layer_p.json`：`0` 单卡、`1` 双卡单组 VQ 编解码切分、`2` 双卡双球层 VQ 切分、`3` 双卡原生 12 组 VQ 切分、`4` 三卡原生 12 组 VQ 切分。
- `Stage2/layer_p.json`：`0` 单卡、`1` 双卡（编码器 vs 交互+解码器）、`2` 三卡（编码器 / 交互块 / 解码器）、`3` 四卡（适合 `default` 20 层 OTB 交互块）。

## 回归与原版一致性测试

```bash
python -m pytest models/tests/test_tianxing_parity.py -q
python -m models.TianXingS2S.TianXing_model
```

[论文](https://www.nature.com/articles/s41612-026-01572-9) · [作者代码](https://github.com/yuxuan-9909/TianXing-S2S)
