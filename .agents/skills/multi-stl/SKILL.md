---
name: multi-stl
description: Multi-STL 时空序列预测框架（PyTorch Lightning）使用指南——训练/测试/可视化命令、多卡层分配（LayerParallel）、模块功能注解、模型迁移、实验产物解读与排错。凡任务涉及本仓库的运行实验、增改模型、配置数据集、多卡分层、解读 work_dirs 产物或修改框架核心时使用。
---

# Multi-STL 渐进式指南

多源数据融合降水/气象临近预报框架：`main.py` 单入口，System-Model 双层架构，
PyTorch Lightning **单进程**驱动（已移除 DDP/FSDP/DeepSpeed），通过 `LayerParallel` +
`layer_p.json` 支持单进程多卡模型层分配。数据为 5D 张量 `[B, T, C, H, W]`。

## 黄金法则（先读，防止踩坑）

1. **代码是唯一事实，README 有漂移**。模型清单以 `Instrument/models.py` 为准，
   参数默认值以 `main.py` 为准，数据配置以 `dataset/*/configs/*.json` 为准。各文档末尾附验证命令。
2. **工程重名会触发 `input()` 交互阻塞**（`main.py` train 分支）。非交互会话
   （AI/CI）务必使用新的 `--ex_name`；`test2` 模型则会直接报错而非询问。
3. **测试模式的配置来自 `work_dirs/<ex>/obj_config.json` 快照**，CLI 仅覆盖
   `batch_size / accelerator / gpus / gpu_count / layer_parallel`。改其他 CLI 参数不会改变已训练工程的测试行为。
4. **`-sc`/`--save_config` 不是保存配置**——它启用 GPU 占卡器（`utils/log.py`
   `train_config`），`manual` 模式会阻塞等待 stdin 输入 `go`。AI 会话不要带 `-sc`。
5. **数据配置的 `metrics` 必须包含 `"mse"`**，否则 `System.__init__` 直接抛错
   （checkpoint 按 val_mse 挑选）。`"cvm"` 生成 csi/pod/far/hss 阈值数组指标。
6. **GPU 与多卡层分配机制**：`--gpus`（物理卡号如 `"0,1"` / `"0,3"` / `"2,1"` 或 `all`）→
   `CUDA_VISIBLE_DEVICES`（在 `import torch` **之前**设置）→ `-lp` / `--layer_parallel`
   选择模型目录 `layer_p.json` 中的策略编号（默认 `"0"` 单卡，`"1"`+ 多卡分层，详见 `modules/layer_parallel.md`）。
   ⚠️ 单卡/CPU 环境下若传 `-lp 1+` 会触发 `input()` 阻塞等待回车/`n`，AI 会话在单卡下务必保持默认 `-lp 0`。
7. **模型完全自包含与迁移白名单（硬规矩）**：
   - 每个 `models/<模型名>/` 必须是高度定制的独立整体；**除继承 `models/Model_system.py` 基类外，严禁在 `models/` 顶层新建公共 `.py` 工具文件，严禁跨模型目录东引西引**（宁可在各自模型目录内保留少量重复代码，也绝不跨模型耦合）。
   - **目录内各文件职责严格分离**：`Model.py` 专做 `System` 框架定制，`<name>_model.py` 专写纯 `nn.Module` 网络结构，`config.py` 放超参配置，所需工具函数/兼容补丁/冻结加载器统一新建各自目录内的 **`utils.py`**（不要硬塞进 `Model.py` 或 `<name>_model.py`）。
   - 迁移只允许改动 `models/<模型名>/` 和 `Instrument/models.py` 的注册分支，其余框架文件一律不动（详见 `migration/`）。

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
