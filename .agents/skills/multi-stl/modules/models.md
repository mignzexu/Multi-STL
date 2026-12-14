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
`layer_p.json` 执行分层，详见 `layer_parallel.md`）。旧版 `distribute_model_layers` /
`resolve_manual_parallel_devices` 仅暂留给尚未迁移的 14 个老模型导入兼容（`gSTA` 已完成迁移试点）。

Hook 流程的完整解释在 `internals.md`（L3）。

## stage_sources.py — 多段冻结加载（现行机制）

给"预训练骨干 + 新增模块"的两段式训练用（ArchesWeatherGen / LaDCast /
TianXingS2S / DuoCast / SSLDM_ISI / WeatherRF / DiffWind / CasCast 均基于它）：

- `read_source(configs, name, role, match_sequence=...)`：读
  `work_dirs/<name>/obj_config.json`，**校验** `in_category / out_category /
  img_size / std_method / std_params`（可选 `total_seq`）与当前配置一致；
  要求 `model/` 下**恰好一个** `epoch*.ckpt`；对 config 和 ckpt 做 sha256 签名。
- `verify_source(...)`：加载完成前后校验签名，防止加载中途来源被改。
- `FrozenStage(ModelLoader)`：冻结的骨干包装，forward 直通。

与 `test2/` 原型（`Model_Loader.py` + `_BACKBONE_BUILDERS` 注册表）的关系与
选型见 `migration/advanced.md`。

## ensemble.py — 集成评估工具

`latitude_weights` / `ensemble_crps`（按纬度加权的经验 CRPS）/
`rollout_ensemble`（逐 member 滚动采样），服务于概率预测模型的独立评估。

## diffusers_compat.py

`RMSNorm` 等新版本 diffusers 特性的兼容层，供 LaDCast / TianXingS2S 的
`upstream/` 代码使用，避免直接依赖新版 diffusers。

## 目录结构约定

```
models/<ModelName>/
├── __init__.py        # 导出 Model 和 <X>_Config（分段式导出 resolve_model）
├── Model.py           # System 子类（或 Stage1/ Stage2/ 分目录）
├── config.py          # Config 类（三种形态见 instrument.md）
├── <name>_model.py    # 网络实现，必须自包含（禁止 import origin/）
└── layer_p.json       # 可选（多卡层分配策略表；分段模型放在具体 Stage 目录）
```

- `models/tests/test_migration_contracts.py`：迁移契约测试（改 System 或迁移
  模型后跑 `python -m pytest models/tests/ -q`）。
- `models/MIGRATION_GUIDE.md`：完整迁移模板（迁移部分 `migration/` 与之互为入口）。
- `models/test2/`：多段训练机制的原型与文档（其 README 是该机制的权威说明）。

## 验证命令

```bash
# System 基类提供的接口
grep -n "def \|class " models/Model_system.py | head -50
# 哪些模型用了 stage_sources
grep -rl "stage_sources import" models/
# 迁移契约测试
python -m pytest models/tests/ -q
```
