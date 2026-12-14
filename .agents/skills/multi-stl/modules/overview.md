# ① 各模块功能注解 — 模块地图（L1）

先看这张表定位模块，再按需读对应的 L2 文档。每个 L2 只讲一个目录，独立可读。

## 模块地图

| 目录/文件 | 职责一句话 | 关键文件 | 深入 |
|---|---|---|---|
| `main.py` | 唯一 CLI 入口：参数解析、GPU 环境时序、train/test 流程分发 | `create_args` / `train()` / `test()` | `main.md` |
| `Instrument/` | 工厂层：按名称动态导入模型/数据集，注入配置 | `models.py`（26 个模型键）、`datasets.py`、`standardizer.py` | `instrument.md` |
| `models/` | 模型仓库 + `Model_system.py`（System 基类 + `LayerParallel` 多卡层分配）；顶层不放杂散工具文件 | `Model_system.py`、`*/Model.py`、`*/utils.py`、`*/layer_p.json` | `models.md`、`layer_parallel.md` |
| `dataset/` | 数据集加载与预处理、数据配置 JSON | `SDweather/`、`WeatherBench/`、`configs/*.json`、`data.txt` | `dataset.md` |
| `train_test/` | 训练/测试引擎：封装 Lightning Trainer、DataLoader、Checkpoint | `trainer.py`、`tester.py` | `train_test.md` |
| `utils/` | 工具库：配置合并、指标记录、标准化、GPU 占卡器 | `cfg_up.py`、`metrics_v2.py`、`std_method.py`、`log.py`、`cfg.py` | `utils.md` |
| `work_dirs/` | 实验产物（每个 `--ex_name` 一个工程目录） | 见 `artifacts/` 部分 | — |

## 依赖方向（谁 import 谁）

```
main.py
  └─> Instrument.models  ──> models/<Model>/Model.py ──> models/Model_system.py
  └─> Instrument.datasets ──> dataset/*/Dataloader     ──> utils.std_method
  └─> train_test.Trainer/Tester ──> (lightning)
  共同依赖 ──> utils（config_update / Recorder / Logger / train_config）
```

要点：
- `Instrument` 是唯一的一级分发层——**模型键和数据集名都注册在这里**，新增任何模型/数据集都要动它。
- `Model_system.py` 被 `models/*/Model.py` 反向依赖（子类继承 System），它又依赖 `utils` 的 Recorder。
- `origin/` 是 gitignore 的外部参考代码，**运行时禁止 import**（迁移规则见 `migration/`）。

## 何时需要 L3

只有当你要**修改 System 基类、配置合并机制或指标统计链**时，才读
`internals.md`（架构深挖）。日常使用/迁移模型不需要。多卡层分配直接读 `layer_parallel.md`。

## 验证命令

```bash
# 一级分发层当前注册的模型键
grep -oP "model_name == [\"']\K[a-z0-9_]+" Instrument/models.py | sort -u
# 数据集分支
grep -n "data_name ==" Instrument/datasets.py
# System 基类规模（行数）
wc -l models/Model_system.py
```
