# Multi-STL

多源数据融合气象时空序列预测与临近预报框架 —— 基于 PyTorch Lightning 的统一训练、评估与可视化平台。

## 目录

- [项目简介](#项目简介)
- [目录结构](#目录结构)
- [快速开始](#快速开始)
- [使用说明](#使用说明)
  - [训练](#训练)
  - [测试](#测试)
  - [多卡层分配（LayerParallel）](#多卡层分配layerparallel)
  - [可视化与曲线绘制](#可视化与曲线绘制)
- [核心架构](#核心架构)
- [已集成的模型](#已集成的模型)
- [数据集](#数据集)
- [配置说明](#配置说明)
- [多阶段独立训练](#多阶段独立训练)

## 项目简介

Multi-STL 是一个面向气象临近预报与时空序列建模的深度学习框架，支持全球再分析格点（WeatherBench）与区域多源观测格点（SDweather）上的风速、降水、云量、温度、雷达回波等变量预测，涵盖从经典确定性网络到扩散模型、流匹配与多阶段潜空间生成的 30+ 模型基线。

核心设计理念：

- **System–Model 双层架构**：
  - **System 层**（`models/Model_system.py`）：所有模型共享的训练基础设施 —— 指标累加、物理量反标准化、Checkpoint 管理、单进程多卡层分配（`LayerParallel`）；
  - **Model 层**（各 `models/*/Model.py`）：具体模型的前向传播、损失函数、优化器与推理滚动逻辑。
- **单进程 + 多卡模型层分配**：框架固定以单进程运行（Lightning `devices=1`），通过 `LayerParallel` + 模型目录下的 `layer_p.json` 按需将模型子层切分到多张 GPU，无需 DDP/FSDP 即可在高分辨率下缓解单卡显存瓶颈，且保持完整 batch 的 BatchNorm 统计量与旧 Checkpoint 兼容。
- **多阶段独立工程训练**：每个训练阶段拥有独立工程目录、配置快照、优化器与权重归属，后阶段通过冻结加载器与 SHA-256 摘要校验安全复用前阶段骨干或编解码器。

## 目录结构

```text
Multi-STL/
├── main.py                      # 统一 CLI 入口，解析参数并调度 train / test
├── visualization.py             # 测试预测结果可视化工具（单图 / 对比图 / GIF）
│
├── models/                      # 模型仓库（34 个模型 / 37 个注册键，各模型目录完全自包含）
│   ├── Model_system.py          # ★ 公共基类 System（LightningModule）+ 多卡层分配类 LayerParallel
│   ├── MIGRATION_GUIDE.md       # 模型迁移规范与模板
│   ├── tests/                   # 迁移契约、OpenSTL 对齐与回归单元测试
│   ├── SimVP_gSTA/              # 默认模型（17 个经典确定性基线均已配备 layer_p.json 与 -mc 配置）
│   ├── FlowCast/ / CasCast/ ... # 扩散模型、流匹配与多阶段前沿气象模型（各目录自带 utils.py）
│   └── test2/                   # 多阶段冻结复用参考原型与详细文档
│
├── dataset/                     # 数据集加载、配置与可视化画笔
│   ├── data.txt                 # 原始数据目录布局说明
│   ├── WeatherBench/            # WeatherBench（/dev/shm mmap 缓存、configs/*.json、vis_WB.py）
│   └── SDweather/               # 山东区域多源观测（/dev/shm mmap 缓存、configs/*.json、vis/）
│
├── Instrument/                  # 工厂装配层
│   ├── models.py                # Model_Instrument：按 -mod（与 -ts）动态加载模型并注入超参
│   ├── datasets.py              # Dataset_Instrument：按 -ds 与 -dc 加载数据集并注入数据配置
│   └── standardizer.py          # Load_Standardizer：标准化 / 反标准化调度
│
├── train_test/                  # 训练与测试引擎
│   ├── trainer.py               # Trainer：封装 Lightning Trainer（单进程）、DataLoader 与 val_mse Checkpoint
│   └── tester.py                # Tester：加载 model/epoch*.ckpt 执行测试循环
│
├── utils/                       # 工具库
│   ├── cfg_up.py                # config_update：运行时配置叠加
│   ├── metrics_v2.py            # Recorder：物理量纲 MAE/MSE/RMSE 与多阈值 CSI/POD/FAR/HSS
│   ├── std_method.py            # None_std / Z_Score / Z_Score_SD：分块 memmap 友好标准化实现
│   ├── plot_metrics.py          # 根据 metrics.json 批量导出训练/验证指标曲线到 TPro/
│   ├── log.py                   # train_config：GPU 显存预占守卫（由 -sc 启用）
│   └── cfg.py                   # Logger：表格日志格式化工具
│
├── .agents/skills/multi-stl/    # 面向 AI Coding Agent 的项目渐进式知识 Skill
├── origin/                      # 外部参考代码（已 gitignore，运行时禁止 import）
└── work_dirs/                   # ★ 实验产物根目录（按 --ex_name 隔离）
    └── <ex_name>/
        ├── obj_config.json      # 实验完整配置快照（含 std_params）
        ├── metrics.json         # 每轮训练/验证 loss、lr 与物理量指标
        ├── result.json          # 测试集最终指标
        ├── model/               # 最佳 epoch*.ckpt（按 val_mse）与 last.ckpt
        ├── outputs/             # 测试抽样预测（out_data.npy / out_label.json）
        ├── vis/                 # visualization.py 输出图像/GIF
        └── TPro/                # utils/plot_metrics.py 输出指标曲线
```

## 快速开始

### 环境要求

- Python ≥ 3.8
- PyTorch ≥ 2.0
- Lightning ≥ 2.0
- NumPy, xarray, timm, diffusers, tqdm, matplotlib（部分前沿模型需 `torchode` / `pot` 等）

### 最简训练与测试

```bash
# 1. 单卡训练（默认 gsta + weatherbench + test 配置）
python main.py --train -ex my_exp --gpus 0

# 2. 切换模型与数据配置
python main.py --train -ex gsta_w3m -mod gsta -ds weatherbench -dc wind_3m -b 4 -e 200 --gpus 0 --num_workers 0

# 3. 测试（自动读取 work_dirs/gsta_w3m/obj_config.json 与最优 ckpt）
python main.py --test -ex gsta_w3m -b 4 --gpus 0 --num_workers 0 --save

# 4. 可视化预测对比与训练曲线
python visualization.py -ex gsta_w3m --contrast
python utils/plot_metrics.py -ex gsta_w3m
```

## 使用说明

### 训练

```bash
python main.py --train \
    -ex <实验名称> \            # 输出到 work_dirs/<实验名称>/，重名会交互询问是否替换
    -mod <模型键> \             # 默认 gsta，完整列表见「已集成的模型」
    -ds <数据集> \              # weatherbench（默认）或 SDweather
    -dc <数据配置> \            # 默认 test，对应 dataset/*/configs/<dc>.json
    -mc <模型配置> \            # 可选，选择 models/*/config.py 中 CONFIGS 的预置方案（如 tp_5_625 / weather）
    -ts <训练阶段> \            # 默认 Stage1，供多阶段模型路由（Stage1 / Stage2 / Stage3）
    -b <批次大小> \             # 默认 32
    -e <训练轮数> \             # 默认 200
    --gpus "0" \                # 物理 GPU ID（"0" / "0,1" / "0,3" / "2,1" / "all"；None 为 CPU）
    -lp 0 \                     # 层分配策略编号：0 为单卡（默认），1+ 读模型目录 layer_p.json
    --precision 32-true \       # 32-true（默认）/ 16-mixed / bf16-mixed
    --accumulate_grad_batches 1 \
    --num_workers 0 \           # mmap 数据建议设为 0
    --data_dir /scratch/mingze/data \
    --seed 42
```

> **注意**：`-sc` / `--save_config` 不是保存配置快照（`obj_config.json` 每次训练都会自动保存），而是启用 `utils/log.py` 中的 GPU 显存占卡器；其默认 `manual` 模式会阻塞等待终端输入 `go`。

### 测试

```bash
python main.py --test -ex <已完成训练的实验名> -b 4 --gpus "0" -lp 0 --num_workers 0 --save
```

- 测试模式从 `work_dirs/<ex_name>/obj_config.json` 重建训练时的完整配置，仅用 CLI 覆盖 `batch_size`、`accelerator`、`gpus`、`gpu_count`、`layer_parallel`（复制/改名工程目录或切换 `-wd` 时自动同步 `work_dirs`/`ex_name`/`obj_dir`；`test2` 额外透传 `prework`/`data_dir`）。
- 自动加载 `work_dirs/<ex_name>/model/` 下以 `epoch` 开头的最佳 Checkpoint，并将物理量纲评估指标写入 `result.json`；开启 `--save` 时按 `save_interval` 抽样写出 `outputs/out_data.npy` 与 `outputs/out_label.json`。

### 多卡层分配（LayerParallel）

当单卡显存不足（如高分辨率 `128×256`）时，可使用内置在 `models/Model_system.py` 中的 `LayerParallel`，在单进程内把模型不同子层切分到多张 GPU：

1. **统一配置位置**：每个具体模型目录（或多阶段模型的具体阶段目录，如 `models/test2/Stage1/`）下放置唯一的 `layer_p.json`。
2. **策略编号（`-lp` / `--layer_parallel`）**：
   - `"0"`（默认）：单卡模式，所有层统一留在主卡（模型目录尚无 `layer_p.json` 也可正常运行）；
   - `"1"`, `"2"`, ...：多卡层分配策略，读取对应编号的 `rules`。
3. **1-based 分配编号自适应物理卡**：
   - 规则中只写抽象的分配编号 `slot`（从 `1` 开始），运行时按 `--gpus` 传入的物理卡顺序自动绑定：
     - `--gpus "0,3" -lp 1` → 分配编号 `1` 落到物理卡 `0`（进程内 `cuda:0`），`2` 落到物理卡 `3`（进程内 `cuda:1`）；
     - `--gpus "2,1" -lp 1` → 分配编号 `1` 落到物理卡 `2`（进程内 `cuda:0`），`2` 落到物理卡 `1`（进程内 `cuda:1`）。
   - `module` 支持精确路径（如 `"enc"`、`"dec"`）以及 `nn.Sequential` / `nn.ModuleList` 切片语法（如 `"hid.enc[0:4]"`、`"hid.enc[4:]"`），无需拆分模型结构、100% 兼容已有 Checkpoint。
4. **单卡防呆交互**：若当前仅检测到单卡或 CPU 却传了 `-lp 1+`，训练与测试都会暂停提示——按 **回车** 忽略 `-lp` 全部落单卡继续，输入 **`n`** 直接报错停止。

全部 **17 个经典确定性时空基线**均已内置开箱即用的 `layer_p.json` 多卡切分策略，以 `models/SimVP_gSTA/layer_p.json` 为例：

```json
{
    "0": {
        "description": "单卡模式：所有层统一留在主卡",
        "mode": "single"
    },
    "1": {
        "description": "2卡层分配示例",
        "default_slot": 1,
        "rules": [
            {"module": "enc", "slot": 1},
            {"module": "hid.enc[0:4]", "slot": 1},
            {"module": "hid.enc[4:]", "slot": 2},
            {"module": "dec", "slot": 1}
        ]
    },
    "2": {
        "description": "3卡层分配示例",
        "default_slot": 1,
        "rules": [
            {"module": "enc", "slot": 1},
            {"module": "hid.enc[0:3]", "slot": 1},
            {"module": "hid.enc[3:6]", "slot": 2},
            {"module": "hid.enc[6:]", "slot": 3},
            {"module": "dec", "slot": 1}
        ]
    }
}
```

运行示例：

```bash
# 2 卡分层训练（0卡 + 1卡；换 "0,3" 或 "2,1" 无需改 json）
python main.py --train -ex gsta_w3m -mod gsta -ds weatherbench -dc wind_3m -b 4 -e 200 --gpus "0,1" -lp 1 --precision 32-true --num_workers 0

# 2 卡分层测试
python main.py --test -ex gsta_w3m -b 4 --gpus "2,1" -lp 1 --num_workers 0 --save
```

### 可视化与曲线绘制

```bash
# 预测结果可视化（需先执行 --test --save）
python visualization.py -ex <实验名>                # 仅看预测
python visualization.py -ex <实验名> --contrast     # 预测 vs 真值对比
python visualization.py -ex <实验名> --input        # 仅看输入序列
python visualization.py -ex <实验名> --gif          # 导出 GIF 动画
python visualization.py -ex <实验名> -pd ./my_vis   # 指定输出目录

# 训练/验证指标曲线（读取 metrics.json，输出到 work_dirs/<实验名>/TPro/）
python utils/plot_metrics.py -ex <实验名>
```

## 核心架构

### 训练与评估流程

```text
main.py
  ├─ 解析 CLI 参数，并在 import torch 之前设置 CUDA_VISIBLE_DEVICES
  ├─ Dataset_Instrument.load_dataset()  → 加载 train/valid mmap 数据并注入数据配置 JSON
  ├─ Model_Instrument.load_model()      → 加载模型类（按 -mod / -ts）并注入模型配置
  ├─ 保存完整配置快照 work_dirs/<ex_name>/obj_config.json
  └─ Trainer.train() → Lightning trainer.fit()
       ├─ on_fit_start          → LayerParallel.apply()（按 -lp 与 layer_p.json 分配子层与 hooks）
       ├─ training_step         → 模型前向与 loss，on_train_batch_end 按 batch_size 加权累计
       ├─ validation_step       → 返回预测与标签，反标准化回物理量纲送入 Recorder
       ├─ on_validation_epoch_end → 计算物理量指标并上报 val_mse，ModelCheckpoint 按最小 val_mse 保存最优 ckpt
       └─ on_train_epoch_end    → 写入本轮训练/验证完整记录到 metrics.json
```

### 配置三层叠加

通过 `utils.cfg_up.config_update()` 按顺序合并，后层覆盖前层：

1. **CLI 参数默认值**（`main.py`）
2. **数据集配置 JSON**（`dataset/*/configs/<dc>.json`）
3. **模型 / 阶段配置类**（`models/*/config.py`）

### 张量与指标约定

- 全框架统一 5D 张量 `[B, T, C, H, W]`，输出变量需在 `in_category` 中连续相邻排列（由 `label_idx` 切片提取）。
- 数据配置中的 `metrics` **必须包含 `"mse"`**，用于 `val_mse` 物理量 Checkpoint 挑选；包含 `"cvm"` 时按 `threshold` 计算多阈值 `csi` / `pod` / `far` / `hss`。

## 已集成的模型

`Instrument/models.py` 共注册 **34 个模型（37 个模型键，含别名）**，全部适配 `System` 基类：

### 1. 经典确定性时空基线（17 个）

以下 17 个模型均已完成 `System` 规范迁移，统一支持 `layer_p.json` 多卡层分配、`-mc` 多方案配置（OpenSTL 系列内置 WeatherBench 对应配置及可配优化器/调度器 `Adam`/`AdamW`/`SGD`/`AdaHessian` + `cosine`/`onecycle`/`step`/`multistep`/`tanh`）、不等长序列（`pre_seq != aft_seq`）与滚动推理。

| 模型 | `-mod` 参数 | 简介 |
|---|---|---|
| **SimVP_gSTA** | `gsta` | 默认模型，大核空间门控注意力视频预测 |
| **SimVP_IncepU** | `simvp_incepu` | SimVP + InceptionU |
| **MSRadar** | `msradar` | MS-RadarFormer，面向雷达/气象数据的时空 Transformer |
| **STPANet** | `stpanet` | 时空渐进注意力网络 |
| **TAU** | `tau` | 时间注意力单元（Temporal Attention Unit） |
| **PoolFormer** | `poolformer` | MetaFormer / PoolFormer 时空变体 |
| **MMVP** | `mmvp` | 多模态视频预测网络 |
| **SwinLSTM-D** | `swinlstm` / `swinlstm_d` | Swin Transformer + LSTM 下采样混合架构 |
| **SwinLSTM-B** | `swinlstm_b` | Swin Transformer + LSTM 基础块架构 |
| **ConvLSTM** | `convlstm` | 卷积 LSTM 基线 |
| **E3DLSTM** | `e3dlstm` | 3D 卷积 Eidetic LSTM |
| **PredRNN** | `predrnn` | 时空记忆循环网络原版 |
| **PredRNNv2** | `predrnnv2` | PredRNN 第二版（含解耦损失） |
| **PredRNN++** | `predrnnpp` | PredRNN++（含梯度高速网络） |
| **MAU** | `mau` | 运动感知单元（Motion-Aware Unit） |
| **MIM** | `mim` | 记忆交互模块（Memory In Memory） |
| **PhyDNet** | `phydnet` | 物理偏微分约束解耦网络 |

### 2. 流匹配、漂移与单阶段/残差扩散模型（8 个）

| 模型 | `-mod` 参数 | 简介 |
|---|---|---|
| **GVBF** | `gvbf` | 支持 `flow` / `biflow` / `condiff` 模式（`-mc` 选择），基于 U-Net + `torchode` |
| **SBFlow** | `sbflow` | Schrödinger Bridge Flow，支持 Sinkhorn OT 耦合（`-mc default` / `ot`） |
| **Drift** | `drift` | 多候选增量 + 正负样本记忆库特征漂移模型 |
| **PreDiff** | `prediff` | Cuboid Transformer 扩散模型（支持可选冻结 diffusers VAE） |
| **CEF** | `cef` | Continuous Ensemble Forecasting（EDM + Song U-Net 连续时效集合预报） |
| **WIND** | `wind` | 3D RoPE U-ViT 联合视频扩散与掩码补全预报 |
| **DiffCast** | `diffcast` | 冻结确定性骨干（`gsta` / `simvp_incepu`）+ 片段残差扩散 |
| **DiffWind** | `diffwind` | 冻结确定性骨干 + 10m 风速误差扩散集合预报 |

### 3. 多阶段独立训练模型（9 个，配合 `-ts Stage1/Stage2/Stage3`）

| 模型 | `-mod` 参数 | 阶段划分简介 |
|---|---|---|
| **FlowCast** | `flowcast` | Stage1 KL-VAE + PatchGAN → Stage2 潜空间 Cuboid CFM（支持集合 CRPS/FSS） |
| **CasCast** | `cascast` | Stage1 骨干 → Stage2 逐帧 VAE → Stage3 级联潜扩散 |
| **DuoCast** | `duocast` | Stage1 骨干 → Stage2 傅里叶低频扩散 → Stage3 频段分离高频潜扩散 |
| **SSLDM-ISI** | `ssldm_isi` / `sisldm_isi` | Stage1 强度与结构监督 VAE → Stage2 潜空间速度扩散 |
| **Weather-RF** | `weather_rf` / `weather-rf` | Stage1 FREUD 流编解码 → Stage2 潜空间掩码流匹配 |
| **ArchesWeatherGen** | `archesweathergen` | Stage1 地球窗口 Transformer 增量预报 → Stage2 流匹配残差生成 |
| **LaDCast** | `ladcast` | Stage1 球面卷积 DCAE → Stage2 GeoRoPE 双流 EDM 潜扩散 |
| **TianXing-S2S** | `tianxing_s2s` | Stage1 81 通道 VQ 编解码 → Stage2 大气/边界双流耦合潜扩散（含日历条件） |
| **Test2** | `test2` | 多阶段独立工程训练与冻结复用标准参考实现（详见 `models/test2/README.md`） |

> 新增或迁移模型请遵守 `models/MIGRATION_GUIDE.md` 规范，迁移后可运行 `python -m pytest models/tests/ -q` 执行全量契约检查、OpenSTL 数值对齐与回归测试。

## 数据集

两个数据集加载器均在首次读取时自动将原始数据构建为 `/dev/shm` 下的 `float32` `.npy` memmap 缓存（带 `fcntl` 文件锁），后续训练直接零拷贝只读加载。数据目录结构参考 `dataset/data.txt`，默认根目录为 `/scratch/mingze/data`（可用 `--data_dir` 覆盖）。

### WeatherBench（`-ds weatherbench`）

全球逐小时再分析网格数据，支持 `5.625°`（`32×64`）、`2.8125°`（`64×128`）、`1.40625°`（`128×256`）三种分辨率；支持 `tp`、`tcc`、`t2m`、`z500`、`t850`、`u10`/`v10`、`orography`、`lsm` 及由 `u10`/`v10` 合成并分段阵风增强的 `w10`。

预定义配置（`dataset/WeatherBench/configs/*.json`）：
- 风速系列：`wind_1s`、`wind_1m`、`wind_3s`、`wind_3m`
- 降水系列：`tp_1s`、`tp_2s`、`tp_3s`、`prediff`
- 单要素 / 多要素 / 冒烟：`t2m_single`、`tcc_single`、`cef`、`test`

### SDweather（`-ds SDweather`）

中国山东区域 10 分钟分辨率多源气象格点（支持 `CW`、`CR`、`CP`、`CL` 及静态地形 `CT`，支持经纬度 `region` 裁剪与跨日连续片段拼接）。

预定义配置（`dataset/SDweather/configs/*.json`）：`config1`、`config2`、`config3`、`wind`。

## 配置说明

### 常用命令行参数（`main.py`）

| 参数 | 简写 | 默认值 | 说明 |
|---|---|---|---|
| `--ex_name` | `-ex` | `test` | 实验名称，输出至 `work_dirs/<名称>/` |
| `--load_model` | `-mod` | `gsta` | 模型注册键 |
| `--dataset` | `-ds` | `weatherbench` | 数据集（`weatherbench` / `SDweather`） |
| `--train` / `--test` | | `False` | 训练模式 / 测试模式（可同时开启） |
| `--batch_size` | `-b` | `32` | 批次大小 |
| `--epoch` | `-e` | `200` | 训练轮数 |
| `--gpus` | | `None` | 物理 GPU ID（如 `"0"`、`"0,1"`、`"0,3"`、`"2,1"`、`"all"`；`None` 用 CPU） |
| `--layer_parallel` | `-lp` | `"0"` | 层分配策略编号：`"0"` 单卡，`"1"`+ 读模型目录 `layer_p.json` |
| `--precision` | | `32-true` | 训练精度（`32-true` / `16-mixed` / `bf16-mixed`） |
| `--accumulate_grad_batches` | | `1` | 梯度累积步数 |
| `--data_config` | `-dc` | `test` | 数据集配置 JSON 名称 |
| `--model_config` | `-mc` | `None` | 模型配置名或配置路径 |
| `--train_stage` | `-ts` | `Stage1` | 多阶段模型的阶段名（如 `Stage1` / `Stage2` / `Stage3`） |
| `--prework` | | `manual` | 来源工程确认模式（`manual` / `default`，供 `test2` 等使用） |
| `--data_dir` | | `/scratch/mingze/data` | 数据根目录 |
| `--work_dirs` | `-wd` | `work_dirs` | 实验输出根目录 |
| `--num_workers` | | `1` | DataLoader worker 数量（mmap 数据建议设为 `0`） |
| `--seed` | | `42` | 随机种子 |
| `--save` | | `False` | 测试时按 `save_interval` 抽样保存预测输出 |
| `--save_config` | `-sc` | `False` | 启用 GPU 占卡器（配合 `--save_mode manual\|auto`） |

### 动态配置键

| 参数 | 来源 | 说明 |
|---|---|---|
| `total_seq` | 数据集 | `[输入帧数, 输出帧数]`，如 `[12, 12]` |
| `test_seq` | 数据集 | 测试时预测输出帧数 |
| `img_size` | 数据集 | 空间网格尺寸 `[H, W]` |
| `in_category` / `out_category` | 数据集 | 输入 / 输出变量列表 |
| `label_idx` | 数据集 | 输出通道在输入通道中的连续切片区间 `[start, end]` |
| `metrics` / `threshold` | 数据集 | 评估指标（须含 `mse`）与分类指标阈值列表 |
| `std_method` / `std_params` | 数据集 | 标准化方法（`z_score` / `z_score_sd` / `None`）与训练集拟合的均值/方差 |

## 多阶段独立训练

适用场景：先独立训练 Stage1（确定性骨干或自编码器），再冻结其最佳权重接入 Stage2 / Stage3（扩散、流匹配或精修网络）。

- **参考原型 `test2`**（完整设计规范见 `models/test2/README.md`）：
  - 每个阶段拥有独立 `Model(System)`、纯网络、优化器与 `work_dirs/<ex_name>/` 工程目录；
  - `ModelLoader` 从来源工程 `obj_config.json` 重建纯网络，严格加载唯一 `epoch*.ckpt` 并锁定冻结与 `eval()`；
  - 通过 `external_state_prefixes` 隔离 checkpoint 归属（保存时剔除冻结来源权重，恢复时自动从来源工程补齐）；
  - 来源工程名通过 `models/test2/Configs/Model_default.json` 与 `--prework manual|default` 确认。
- **各前沿多阶段模型的自包含来源加载**：
  - `FlowCast`、`CasCast`、`DuoCast`、`DiffCast`、`DiffWind`、`SSLDM_ISI`、`WeatherRF`、`ArchesWeatherGen`、`LaDCast`、`TianXingS2S` 等均在各自模型目录内的 `utils.py`（或阶段子目录）中独立实现来源校验、SHA-256 摘要核验与冻结加载，保持每个模型目录完整独立。

```bash
# Test2 两阶段示例
python main.py --train -mod test2 -ts Stage1 -mc config_1 -ex t2_stage1 -ds weatherbench -dc test -e 5 -b 1 --gpus 0 --num_workers 0
python main.py --train -mod test2 -ts Stage2 -mc config_1 -ex t2_stage2 -ds weatherbench -dc test -e 5 -b 1 --gpus 0 --num_workers 0 --prework manual
python main.py --test -ex t2_stage2 -b 1 --gpus 0 --num_workers 0 --prework default
```

各前沿模型的详细阶段训练与集合评估说明，请直接查阅对应目录下的 `models/<ModelName>/README.md`。

## 许可证

本项目仅供研究使用。
