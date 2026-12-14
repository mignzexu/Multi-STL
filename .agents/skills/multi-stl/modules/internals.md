# 框架内部机制深挖（L3，仅改框架核心时读）

日常训练/测试/迁移模型**不需要**本文。只有修改 `Model_system.py`、配置合并
机制或指标统计链时才读。

## System-Model 双层职责

```
LightningModule
└── System（models/Model_system.py）        ← 单进程训练基础设施（勿在子类重复实现）
     ├── 构造：configs 快照属性 / self.model / criterion / standardizer / recoder / layer_parallel
     ├── 多卡层分配：on_fit_start / on_test_start → LayerParallel.apply()（见 layer_parallel.md）
     ├── 单进程兼容桩：_dist_is_ready(False) / _is_global_zero(True) / _all_reduce_sum(原样返回，供 FlowCast 兼容)
     ├── train hooks：on_train_epoch_start(重置+register_epoch)
     │                 → training_step(子类) → on_train_batch_end(累计 loss×bs)
     │                 → on_train_epoch_end(均值 log + recorder + save_process)
     ├── valid hooks：on_validation_epoch_start(重置)
     │                 → validation_step(子类) → on_validation_batch_end(累计+指标)
     │                 → on_validation_epoch_end(metrics_statistics→val_mse log→best 跟踪)
     └── test hooks：test_prepare → test_step(子类 forward+反标准化+抽样)
                      → on_test_epoch_end(result.json→outputs/)
```

子类契约（5 个必须实现的方法）详见 `../migration/adapt.md`。

## 配置三层合并

```
CLI argparse 默认值 (main.py)
  ← 覆盖：数据集 JSON（Dataset_Instrument，mode='train' 时）
  ← 覆盖：模型 Config 类（Model_Instrument，mode='train' 时）
  == obj_config.json 快照（main.train 写入，test 的事实来源）
```

全部经 `utils.cfg_up.config_update`（setattr）。注意：**test 模式完全不注入**，
`obj_config.json` 里的动态键（total_seq/img_size/std_params...）在训练时已定型。

## 指标统计（单进程）

已移除 `torch.distributed` / DDP / FSDP 多进程聚合。每个 batch 用 `loss × batch_size`
加权累加，epoch 末 `_global_average(local_sum, local_count)` 直接相除；`Recorder` 在
反标准化后的物理量纲上累计并输出指标。子类仍不应手动写 epoch 统计或调用 `Recorder`。

## val_mse 监控链（checkpoint 的判据）

```
on_validation_batch_end → Recorder.within_the_epoch（反标准化后累计物理量指标）
on_validation_epoch_end → metrics_statistics()
                        → val_mse = mean(各类别 mse)   ← 与 metrics.json 同源同值
                        → self.log("val_mse", ...)      ← ModelCheckpoint monitor
                        → 优于 best_valid_loss 时打印最佳
```

注意指标在**物理量纲**（de_standardizing 之后）上计算。

## 测试落盘细节

- `test_prepare`：绑定 `data_idx`、重置 `save_list` / `label_list`
- `test_sample`：`lab % save_interval == 0` 的 batch 里取**第一个**样本
  后 break——每 batch 至多 1 个样本入 save_list
- `test_save`：写出 `outputs/out_data.npy + out_label.json`。label 存的是
  **data_idx 样本索引**（非标签数据）

## 优化器与调度

`optimizer_steps()` 用 `trainer.estimated_stepping_batches` 要求有限步数预算；
`step_lr(optimizer, warmup_steps=..., min_factor=..., constant=...)` 构造
step 间隔的 LambdaLR（线性 warmup + cosine 衰减），子类在 configure_optimizers
里选择使用。子类应把 optimizer 存 `self._last_configured_optimizer` 供
`current_lr()` 使用。

## 验证命令

```bash
# LayerParallel 实现
sed -n '60,160p' models/Model_system.py
# hooks 全景
grep -n "def on_\|def training_step\|def validation_step\|def test_" models/Model_system.py
```
