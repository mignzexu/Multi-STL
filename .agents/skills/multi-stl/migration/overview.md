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

## 迁移边界与自包含原则（硬约束，先于一切步骤）

迁移**只允许改动两处**：

1. `models/<YourName>/` —— 新增的模型目录，全部模型代码与工具都在这里
2. `Instrument/models.py` —— 追加 elif 注册分支

**严禁事项**：
- **禁止改动框架及其他模型**：`main.py`、`models/Model_system.py`、`Instrument/datasets.py`、`Instrument/standardizer.py`、`train_test/`、`utils/`、`dataset/` 及其他既有模型目录一律不动；
- **禁止在 `models/` 顶层新建公共工具 `.py`、禁止跨模型东引西引**：每个模型必须完全自包含（除继承 `models/Model_system.py` 基类外，宁可各模型目录内有重复代码，也严禁抽公共文件堆到 `models/` 顶层或跨模型目录 import）；
- **文件职责必须清晰分离**（不要把工具函数硬塞进 `Model.py` 或 `<name>_model.py`）：
  - `Model.py`：高度定制的 `System` 子类（训练/验证/推理/优化器与框架对接）
  - `<name>_model.py`：纯 `nn.Module` 网络层定义与前向计算
  - `config.py`：模型超参配置类
  - `utils.py`（需要时新建）：统一存放该模型所需的全部工具函数、兼容补丁、来源加载器等
  - `loss.py`（可选）：自定义损失函数；`layer_p.json`（可选）：多卡层分配策略表

若发现"不改框架跑不通"：先回头检查契约适配（`adapt.md` 的返回 dict 键、
5 个方法、hooks 覆盖写法）——System 子类可以覆盖 hooks 与属性（记得先
`super()`），框架预留的扩展点足够；仍解决不了就**停下来向用户说明**，
不要擅自越界改文件。

## 按状态路由（L2）

| 你现在的状态 | 读 |
|---|---|
| 模型代码已按 System 契约写好，还没接进 CLI | `register.md`（目录结构 + Config + Instrument 注册） |
| 有独立模型代码，要改造成 System 子类 | `adapt.md`（5 方法契约 + 返回 dict 键 + 禁止事项） |
| 要做"预训练骨干冻结 + 新模块"两段式训练 | `advanced.md`（多段训练自包含来源加载 + 冻结 + 多卡层分配） |

多数迁移三步走：**adapt（改造模型）→ register（注册）→ 自检（测试）**。

## 模型迁移完成前必须检查

- [ ] `models/<Name>/` 职责清晰：`__init__.py` / `Model.py`（System 定制）/ `<name>_model.py`（纯 nn.Module）/ `config.py`（超参），工具函数统一进本目录 `utils.py`（不硬塞）
- [ ] **完全自包含**：不 import `origin/`，**不在 `models/` 顶层放公共 `.py`，不跨模型目录互引**
- [ ] `Model.py` 继承 System，实现 5 个方法，返回 dict 键完全符合契约
- [ ] 网络结构、参数量与原始实现一致。
- [ ] 参数初始化方式及顺序与原始实现一致。
- [ ] 前向传播及反向传播通过验证。
- [ ] 训练和验证损失函数分别与原实现核对。
- [ ] 优化器类型及超参数正确。
- [ ] 调度器类型、更新频率及学习率曲线正确。
- [ ] `config.py` 中声明的参数实际生效。
- [ ] `-mc` 使用完整、独立的硬编码配置字典。
- [ ] 未引入自动配置推断及配置继承机制。
- [ ] 未在模型内部定义或覆盖 checkpoint 保存策略。
- [ ] 最佳 checkpoint 固定由框架按 `val_mse` 选择。
- [ ] `Instrument/models.py` 加 elif 分支（检查无重复注册）
- [ ] 如需多卡分层：在 `models/<Name>/`（分段式在具体 `Stage*/`）新建唯一 `layer_p.json`，**保留 `nn.Sequential`/`nn.ModuleList` 不拆变量**（参考 `models/SimVP_gSTA/layer_p.json` 与 `../modules/layer_parallel.md`）
- [ ] **全程只改动了 `models/<Name>/` 与 `Instrument/models.py` 两处**（迁移边界）
- [ ] 数据配置 `metrics` 含 `"mse"`（框架强制）
- [ ] 跑 `python -m pytest models/tests/ -q`（迁移契约测试）
- [ ] 小数据冒烟：`python main.py --train -ex <name>_smoke -mod <key> -e 1 -b 1`
- [ ] 原始源码可运行时，进行跨框架数值一致性测试。
- [ ] 未验证的差异必须明确说明。

## 与既有文档的关系

`models/MIGRATION_GUIDE.md` 是完整代码模板的权威文本（本文不重复其代码块）；
本部分提供路由、自包含文件职责规范与校验清单。两者冲突时以代码和本规范为准。

## 验证命令

```bash
# 迁移契约测试
python -m pytest models/tests/ -q
# 已迁移模型的标准结构示例
ls models/SimVP_gSTA/
```
