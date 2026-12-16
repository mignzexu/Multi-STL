---
name: multi-stl
description: Multi-STL 时空序列预测框架（PyTorch Lightning）使用指南——训练/测试/可视化命令、多卡层分配（LayerParallel）、模块功能注解、模型迁移、实验产物解读与排错。凡任务涉及本仓库的运行实验、增改模型、配置数据集、多卡分层、解读 work_dirs 产物或修改框架核心时使用。
---

# Multi-STL 渐进式指南

多源数据融合降水/气象临近预报框架：`main.py` 单入口，System-Model 双层架构，
PyTorch Lightning **单进程**驱动（已移除 DDP/FSDP/DeepSpeed），通过 `LayerParallel` +
`layer_p.json` 支持单进程多卡模型层分配。数据为 5D 张量 `[B, T, C, H, W]`。

## 黄金法则（先读，防止踩坑）

1. **配置来源** 模型注册、参数默认值和数据配置分别查 `Instrument/models.py`、`main.py` 和 `dataset/*/configs/*.json`，测试以 `work_dirs/<ex>/obj_config.json` 为准，允许覆盖的参数见 `cli/test_vis.md`。
2. **非交互运行** 训练用新工程名，禁用占卡参数 `-sc`，CPU 或单卡保持 `-lp 0`，多卡按 `--gpus` 的物理卡顺序选择匹配的 `layer_p.json` 策略。
3. **最佳 checkpoint** 数据配置的 `metrics` 必须包含 `"mse"`，由 Trainer 统一按反标准化后的 `val_mse` 最小值选择最佳权重，模型不得配置或覆盖此规则。
4. **模型迁移** 只改目标模型目录和 `Instrument/models.py` 对应注册分支，按 `migration/register.md` 分离文件职责，模型自包含，禁止跨模型导入或在 `models/` 顶层新增公共工具。

## 四部分导航（按任务进入，各部分内部再渐进披露）

| 任务 | 进入 | 首读 |
|------|------|------|
| 了解某目录/模块的职责与实现 | `modules/` | `modules/overview.md` |
| 新增/迁移一个模型进框架 | `migration/` | `migration/overview.md` |
| 跑训练/测试/可视化命令、排错 | `cli/` | `cli/overview.md` |
| 解读 work_dirs 下的实验产物 | `artifacts/` | `artifacts/overview.md` |

各部分 `overview.md` 是入口（L1），内含向 L2 细分文档的路由；只有 `modules/internals.md`
是 L3 深挖（改框架核心时才读）。

## 30 秒速览

```bash
# 训练（默认 gsta + weatherbench）
python main.py --train -ex my_exp -gpus 0

# 切模型/数据集/数据配置（模型键见 modules/instrument.md，配置名见 modules/dataset.md）
python main.py --train -ex exp2 -mod msradar -ds weatherbench -dc wind_3s

# 测试（读取 work_dirs/my_exp/obj_config.json，按 val 指标最优 ckpt）
python main.py --test -ex my_exp -b 8 --save

# 可视化预测结果
python visualization.py -ex my_exp            # --contrast 对比 / --gif 动画 / --input 仅输入
# 多卡层分配：--gpus 指定任意物理卡序 + -lp 指定 layer_p.json 策略编号（如 gsta 2卡）
python main.py --train -ex exp3 -mod gsta -dc wind_3m -b 4 --gpus "0,1" -lp 1
```

多卡层分配机制与 `layer_p.json` 规范详见 `modules/layer_parallel.md`（试点示例见 `models/SimVP_gSTA/layer_p.json`）。

## 快速验证命令

```bash
# 当前注册的全部模型键（以代码为准）
grep -oP "model_name == [\"']\K[a-z0-9_]+" Instrument/models.py | sort -u
# main.py 全部 CLI 参数
grep -oP "add_argument\('\K[^']+" main.py
# 数据集配置文件清单
ls dataset/WeatherBench/configs/*.json dataset/SDweather/configs/*.json
```
