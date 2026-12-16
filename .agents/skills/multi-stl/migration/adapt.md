# System 契约详解（L2）— 把独立模型改造成 System 子类

完整代码模板见 `models/MIGRATION_GUIDE.md` 第 2/3/4 节；本文是契约速查与
MIGRATION_GUIDE 之外的补充（unpack_batch、metadata、优化器约定）。

## 模型迁移的职责边界

完整复现原始模型的算法行为，同时遵守 Multi-STL 的工程架构和统一实验管理规则。禁止为复现源项目而修改或绕过框架级约定。

| 功能 | 遵循原始项目 | 遵循 Multi-STL |
|---|:---:|:---:|
| 网络结构 | ✅ | |
| 权重初始化 | ✅ | |
| 前向计算 | ✅ | |
| 训练损失函数 | ✅ | |
| 验证损失函数 | ✅ | |
| 优化器及其参数 | ✅ | |
| 学习率调度器及更新方式 | ✅ | |
| 模型超参数数值 | ✅ | |
| 配置组织形式 | | ✅ |
| 数据加载与标准化接口 | | ✅ |
| Checkpoint 保存策略 | | ✅ |
| 最佳模型选择指标 | | ✅ |
| 日志及指标统计 | | ✅ |
| 多卡层分配 | | ✅ |
| 训练及测试入口 | | ✅ |

`val_loss` 仅用于验证损失统计。即使源项目按 `val_loss` 选权重，也不得在模型配置中添加监控字段，或在 Lightning 钩子中改写 `ModelCheckpoint` 的监控指标、比较方式和文件名。

## 必须实现的 5 个方法

| 方法 | 职责 | 关键约束 |
|---|---|---|
| `get_model()` | 返回 `nn.Module` 网络实例 | System 构造时调用一次，存 `self.model` |
| `forward(batch_x, batch_y=None, **kwargs)` | **推理接口**（仅测试时框架调用） | 处理 test_seq 与 aft_seq_length 的关系（见下） |
| `configure_optimizers()` | 优化器（+可选调度） | 存 `self._last_configured_optimizer = optimizer` |
| `training_step(batch, batch_idx)` | 训练前向+loss | 返回 dict（键见下） |
| `validation_step(batch, batch_idx)` | 验证前向+loss | 返回 dict（键见下） |

## 返回 dict 键（严格）

```python
# training_step —— loss 带梯度，train_loss detach
{"loss": loss, "train_loss": loss.detach(), "batch_size": batch_x.shape[0]}
# validation_step —— output/label 供指标计算（标准化空间即可，基类统一反标准化）
{"val_loss": loss.detach(), "batch_size": batch_x.shape[0],
 "output": pred.detach(), "label": label.detach()}
```

少一个键，基类 hooks 就静默少算一份统计（`on_*_batch_end` 对 None 容错）。

## batch 解包与标签切片

- System.`unpack_batch(batch)` 接受 2 元或 3 元：`(history, target[, metadata])`；
  history/target 必须是 `[B,T,C,H,W]` 5D；metadata 必须是 Mapping（forward 的
  kwargs，例如滚动预测所需辅助信息）。
- 标签切片统一写法：`label = batch_y[:, :, self.label_idx[0]:self.label_idx[1]]`
  （label_idx 来自数据配置，指输出通道在输入类别里的区间）。

## 训练用 self.model，测试走 forward

- training_step / validation_step 内**直接 `self.model(batch_x)`**，不要调
  `self.forward()`（forward 可能含滚动预测逻辑，训练时既慢又非预期）
- test_step（基类）调 `self(batch_x, **metadata)` 即 forward，随后自动反标准化

## forward 的 test_seq 三态

```
test_seq == aft_seq_length  → 直接返回
test_seq <  aft_seq_length  → 截取前 test_seq 帧
test_seq >  aft_seq_length  → 滚动预测：多次调用 self.model 拼接（参考 SimVP_gSTA）
```

## System 免费提供的属性（勿重复定义）

`self.configs / self.model / self.criterion（默认 MSELoss）/ self.standardizer /
self.recoder / self.pre_seq_length / self.aft_seq_length / self.label_idx /
self.test_seq / self.batch_size`

自定义损失：`__init__` 里 `super().__init__(configs)` 之后覆盖
`self.criterion = MyLoss()`。复杂损失（带中间输出）参考 STPANet 的 loss_bridge。

## 七条禁止事项

1. 训练/验证中 `self.log(..., sync_dist=True)` —— 框架固定单进程，统一由基类统计
2. 手动实现 epoch 级统计（on_*_epoch_end 里算均值/清列表）—— 基类已做
3. 手动调用 Recorder —— 基类 hooks 负责
4. 在模型 `forward()` 里手写 `.to("cuda:1")` 硬分卡 —— 统一用模型目录 `layer_p.json` + `LayerParallel`（见 `../modules/layer_parallel.md`）
5. 训练/验证中调 `self.forward()` —— 用 `self.model()`
6. import `origin/` —— gitignore 的外部参考，不可依赖
7. **在 `models/` 顶层建公共工具 `.py` 或跨模型目录东引西引，或把工具函数硬塞进 `Model.py` / `<name>_model.py`** —— 所需工具一律放到当前模型目录自己的 `utils.py` 中，保证每个模型都是独立整体

可选覆盖 hooks（如 `on_train_epoch_start`）必须先 `super()`。

**边界**：适配只发生在 `models/<YourName>/` 目录内。不要为了适配去修改
`models/Model_system.py`、`train_test/`、`utils/` 或 `main.py`——System
子类可以覆盖 hooks 与属性（先 `super()`），这就是框架预留的扩展点；
覆盖仍不能满足需求时，停下来向用户说明，而不是改框架。

## 验证命令

```bash
# 契约测试（覆盖返回 dict 键等）
python -m pytest models/tests/ -q
# 对照一个标准实现
sed -n '1,80p' models/TAU/Model.py
```
