# train_test/ — 训练与测试引擎（L2）

## Trainer（trainer.py）

`Trainer(configs, model, train_dataset, val_dataset)`：

1. `model(configs)` 实例化（传入的是类，不是实例）
2. 建 `work_dirs/<ex>/model/` checkpoint 目录
3. DataLoader：训练集 `shuffle=True, drop_last=True`；验证集两者皆 False
4. **Checkpoint 策略**（`ModelCheckpoint`）：
   - `filename="epoch{epoch:03d}-val_mse{val_mse:.6f}"`
   - `monitor="val_mse"`（mode=min）、`save_top_k=1`、`save_last=True`
   - 即：只保留验证 MSE 最优的 1 个 + `last.ckpt`（覆盖式，不是每个 save_interval 留一个）
5. `_build_dataloader` 细节：
   - 固定单进程（`devices=1`，无 DDP/FSDP/DeepSpeed），直接使用 `int(self.configs.batch_size)`
   - `num_workers` 默认取 CLI（1）；mmap 数据建议先 0
   - `pin_memory` 默认 =（accelerator=="gpu"）
   - workers>0 时 `persistent_workers=True`、`prefetch_factor=2`

## Tester（tester.py）

`Tester(configs, model, save, test_dataset)`：

- 测试 DataLoader：`shuffle=False, drop_last=False`
- Lightning Trainer：关闭 logger/checkpoint/model_summary
- **`get_path()` 挑选规则**：取 `model/` 目录下**第一个** `epoch` 开头的文件
  （listdir 顺序）。因为 save_top_k=1，正常只有一个 epoch ckpt + last.ckpt
  （last 不以 epoch 开头，天然被排除）。老工程文件名是 `epoch*-val_loss*.ckpt`
  同样能命中——按"第一个"而非"最优"解析，多 epoch 文件并存时结果取决于目录序。
- `test()`：先 `model.test_prepare(data_idx, save)`（准备样本索引与落盘状态），
  再 `trainer.test(model=..., dataloaders=..., ckpt_path=model_path)`。

## 与 System 的分工

Trainer/Tester 只管 **Lightning 编排与数据装载**；loss/指标/checkpoint 监控值的
上报全部由 `models/Model_system.py` 的 hooks 完成（见 `internals.md`）。

## 验证命令

```bash
# checkpoint 命名与监控项
grep -n "ModelCheckpoint" -A 10 train_test/trainer.py
# ckpt 挑选逻辑
grep -n "def get_path" -A 13 train_test/tester.py
# 某工程现存 ckpt
ls work_dirs/<ex>/model/
```
