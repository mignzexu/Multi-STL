# ② 模型迁移指南 — 总览（L1）

把独立 PyTorch/Lightning 模型接入 System 架构，自动获得多卡层分配（`LayerParallel`）、
指标统计、checkpoint 管理、多段训练能力。

## 迁移前后差异（心智模型）

```
迁移前（独立 LightningModule）              迁移后（System 子类）
────────────────────────────              ──────────────────────
自己写 __init__ 全套初始化                 super().__init__(configs) 全部代劳
training_step 里 self.log(sync_dist)      只返回 dict，统计由基类聚合
on_*_epoch_end 手动算均值、写文件          基类 hooks 自动完成
自己管 Recorder/checkpoint                 基类 + Trainer 托管
测试逻辑另写一套                           forward() 即推理接口
```

核心转变：**你只写"这个模型怎么前向、怎么算 loss"，其余全是框架的**。

## 迁移边界（硬约束，先于一切步骤）

迁移**只允许改动两处**：

1. `models/<YourName>/` —— 新增的模型目录，全部模型代码都在这里
2. `Instrument/models.py` —— 追加 elif 注册分支

**其余文件一律禁止修改**：`main.py`、`models/Model_system.py`、
`Instrument/datasets.py`、`Instrument/standardizer.py`、`train_test/`、
`utils/`、`dataset/`、以及其他既有模型目录。

若发现"不改框架跑不通"：先回头检查契约适配（`adapt.md` 的返回 dict 键、
5 个方法、hooks 覆盖写法）——System 子类可以覆盖 hooks 与属性（记得先
`super()`），框架预留的扩展点足够；仍解决不了就**停下来向用户说明**，
不要擅自越界改文件。

## 按状态路由（L2）

| 你现在的状态 | 读 |
|---|---|
| 模型代码已按 System 契约写好，还没接进 CLI | `register.md`（目录结构 + Config + Instrument 注册） |
| 有独立模型代码，要改造成 System 子类 | `adapt.md`（5 方法契约 + 返回 dict 键 + 禁止事项） |
| 要做"预训练骨干冻结 + 新模块"两段式训练 | `advanced.md`（stage_sources 机制 + 冻结 + DDP） |

多数迁移三步走：**adapt（改造模型）→ register（注册）→ 自检（测试）**。

## 一页 checklist

- [ ] `models/<Name>/` 四件套：`__init__.py` / `Model.py` / `config.py` / `<name>_model.py`
- [ ] `<name>_model.py` 自包含，**不 import `origin/`**（gitignore 的参考代码）
- [ ] `Model.py` 继承 System，实现 5 个方法，返回 dict 键完全符合契约
- [ ] `config.py` 按形态写（无参 / 接受 `-mc` / 接受 `-mc + train_stage`）
- [ ] `Instrument/models.py` 加 elif 分支（检查无重复注册）
- [ ] 如需多卡分层：在 `models/<Name>/`（分段式在具体 `Stage*/`）新建唯一 `layer_p.json`，**保留 `nn.Sequential`/`nn.ModuleList` 不拆变量**（参考 `models/SimVP_gSTA/layer_p.json` 与 `../modules/layer_parallel.md`）
- [ ] **全程只改动了 `models/<Name>/` 与 `Instrument/models.py` 两处**（迁移边界）
- [ ] 数据配置 `metrics` 含 `"mse"`（框架强制）
- [ ] 跑 `python -m pytest models/tests/ -q`（迁移契约测试）
- [ ] 小数据冒烟：`python main.py --train -ex <name>_smoke -mod <key> -e 1 -b 1`

## 与既有文档的关系

`models/MIGRATION_GUIDE.md` 是完整代码模板的权威文本（本文不重复其代码块）；
本部分提供路由、校验清单和 MIGRATION_GUIDE 未覆盖的新机制（分段式模型、
stage_sources）。两者冲突时以代码为准。

## 验证命令

```bash
# 迁移契约测试
python -m pytest models/tests/ -q
# 已迁移模型的标准结构示例
ls models/SimVP_gSTA/
```
