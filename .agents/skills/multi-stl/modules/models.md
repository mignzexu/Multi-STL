# models/ — 模型仓库（L2）

## Model_system.py — System 基类（核心）

所有模型继承 `System(l.LightningModule)`，获得全部训练基础设施。子类只需实现
5 个方法（契约细节见 `migration/adapt.md`）：`get_model` / `forward` /
`configure_optimizers` / `training_step` / `validation_step`。

System 在构造时：
- 从 configs 读 `total_seq / label_idx / test_seq / batch_size`
- 建 `self.model`（子类 get_model）、`self.criterion`（默认 MSELoss）、
  `self.standardizer`、`self.recoder`
- **校验数据配置 `metrics` 含 `"mse"`**，否则抛错（checkpoint 按 val_mse 选）

System 同时内置多卡层分配类 **`LayerParallel`**（在 `on_fit_start` / `on_test_start` 按模型目录
`layer_p.json` 执行分层，详见 `layer_parallel.md`）。全部 17 个经典时空基线模型均已迁移至
`LayerParallel` + `layer_p.json`；旧版 `distribute_model_layers` /
`resolve_manual_parallel_devices` 仅保留作为向后兼容桩（仓库内已无调用方）。

Hook 流程的完整解释在 `internals.md`（L3）。

## 自包含目录结构约定（硬规矩）

`models/` 顶层**只保留公共基类 `Model_system.py`、文档/测试与各独立模型目录**；严禁在 `models/` 顶层新建零散公共 `.py` 工具模块，严禁跨模型目录东引西引（宁可各模型目录内保留少量重复，也要作为一个独立整体维护）。

每个模型目录内按职责清晰分工：

```text
models/<ModelName>/
├── __init__.py        # 导出 Model 和 <X>_Config（分段式导出 resolve_model）
├── Model.py           # 高度定制的 System 子类（框架对接、训练/验证/推理/优化器）
├── <name>_model.py    # 纯网络结构定义（主打 nn.Module 层与前向计算，禁止 import origin/）
├── config.py          # Config 类（三种形态见 instrument.md）
├── utils.py           # 可选：该模型自包含的全部工具函数/兼容补丁/冻结来源加载器（不要硬塞进 Model.py 或 <name>_model.py）
├── loss.py            # 可选：自定义损失函数
└── layer_p.json       # 可选：多卡层分配策略表（分段模型放在具体 Stage*/ 目录）
```

- `models/tests/test_migration_contracts.py`：迁移契约测试（改 System 或迁移
  模型后跑 `python -m pytest models/tests/ -q`）。
- `models/MIGRATION_GUIDE.md`：完整迁移模板（迁移部分 `migration/` 与之互为入口）。
- `models/test2/`：多段训练机制的原型与文档（其 README 是该机制的权威说明）。

## 验证命令

```bash
# System 基类提供的接口
grep -n "def \|class " models/Model_system.py | head -50
# 确认 models/ 顶层干净（只有 Model_system.py 与模型目录）
ls -la models/
# 迁移契约测试
python -m pytest models/tests/ -q
```
