# dataset/ — 数据集层（L2）

## 结构

```
dataset/
├── data.txt                # 数据根目录布局说明（权威）
├── SDweather/              # 中国区域站点观测
│   ├── dataloader_SD.py    # SD_Dataloader / SD_Painter（可视化画笔）
│   ├── configs/            # config1/2/3.json + wind.json + loader.py
│   └── vis/
└── WeatherBench/           # 全球再分析基准
    ├── dataloader_WB.py    # WB_Dataloader
    ├── configs/            # 12 个 JSON + loader.py
    └── vis_WB.py
```

## 配置机制

`configs/loader.py` 的 `<X>_config(config_name)` 读取**同名 JSON 文件**
（`-dc` 传的是文件名不带 `.json`）。文件不存在直接 `FileNotFoundError`。

**WeatherBench 可用 `-dc`**：`test`、`tp_1s`、`tp_2s`、`tp_3s`、`wind_1s`、
`wind_3s`、`wind_1m`、`wind_3m`、`t2m_single`、`tcc_single`、`cef`、`prediff`
**SDweather 可用 `-dc`**：`config1`、`config2`、`config3`、`wind`

（根 README 写的 "config1~config5" 不准确，以上为当前实际文件。）

## 配置 JSON 字段（以 wind_3s.json 为例）

| 字段 | 例值 | 说明 |
|---|---|---|
| `train_range` / `valid_range` / `test_range` | `["2010","2015"]` | 年份区间 |
| `in_category` / `out_category` | `["w10"]` | 输入/输出物理量（w10=10米风，tp=降水，t2m=温度，tcc=云量…） |
| `total_seq` | `[12, 12]` | `[输入帧数, 输出帧数]` |
| `test_seq` | `12` | 测试时输出的帧数 |
| `resolusion` | `"1.40625"` | 分辨率（对应 WB 子目录） |
| `img_size` | `[128, 256]` | 空间尺寸 H×W |
| `data_stride` | `1` | 采样步长 |
| `save_interval` | `100` | 测试落盘抽样间隔 |
| `metrics` | `["mae","mse","rmse","cvm"]` | **必须含 mse**；cvm→csi/pod/far/hss |
| `threshold` | `[[8.0,13.9,20.8]]` | 每个输出类别一组分类指标阈值 |
| `std_method` | `"z_score"` | `z_score` / `z_score_sd` / `None` |

这些键经 `Dataset_Instrument` **动态注入** configs（覆盖 CLI 同名值）；
`std_params` 在运行时由加载器计算后写回。

## 数据目录布局（data.txt）

`--data_dir` 默认 `/scratch/mingze/data`（根 README 的旧路径已失效）：

```
<data_dir>/WB/<分辨率>deg/<变量名>/...        # 如 WB/5_625deg/total_precipitation
<data_dir>/SD/<CR|CP|...>/<年>/<YYYYMMDD_H>.npy
```

## Dataloader 约定

- 返回 `(history, target[, metadata])`：history/target 均为 `[B,T,C,H,W]` 5D；
  metadata 为 Mapping（model 的 kwargs），System.`unpack_batch` 会校验。
- 内部持 standardizer：训练时 `data_params()` 拟合标准化参数，测试/指标用
  `metric_params()`。

## 验证命令

```bash
ls dataset/WeatherBench/configs/*.json | xargs -n1 basename
ls dataset/SDweather/configs/*.json | xargs -n1 basename
# 任一配置的全部字段
cat dataset/WeatherBench/configs/wind_3s.json
# 数据目录布局
cat dataset/data.txt
```
