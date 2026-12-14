# model/ — checkpoint 规则（L2）

## 文件构成

```
work_dirs/<ex>/model/
├── epoch{epoch:03d}-val_mse{val_mse:.6f}.ckpt   # 验证最优（save_top_k=1，覆盖式）
└── last.ckpt                                     # 最新轮（续训用）
```

- **新老命名差异**：老工程是 `epoch*-val_loss*.ckpt`（如 `epoch195-val_loss0.061978.ckpt`），
  现行代码按 `val_mse` 命名（`train_test/trainer.py` 的 ModelCheckpoint 配置）。
  两者都是"验证最优"语义，解析时按 `epoch` 前缀匹配即可。
- `save_weights_only=False`：完整 Lightning ckpt（含 optimizer 状态），
  直接可续训。
- `save_top_k=1`：新 ckpt 优于旧值时覆盖，目录里正常**只有一个** epoch ckpt。

## 监控值口径

`val_mse` = 该轮验证**各输出类别物理量 mse 的平均**
（`System.on_validation_epoch_end` 上报；与 `metrics.json` 中 valid 的 mse
同源同值）。指标在反标准化后的物理量纲上计算。

## 测试如何挑 ckpt

`Tester.get_path()`：取 `model/` 下**第一个** `epoch` 开头的文件（listdir 顺序，
非按指标排序）。因 save_top_k=1 只有一个 epoch ckpt，正常等价于"最优"；
若手动拷入多个 epoch ckpt，选择结果取决于目录序——保持目录干净。

## 多段训练的额外约束

各多段模型目录内 `utils.py` 中的 `read_source` 要求来源工程 `model/` 下**恰好一个** `epoch*.ckpt`
（0 个或多个直接报错）。所以：**不要往作为骨干来源的工程里塞多余 ckpt**。

## 常用操作

```bash
# 查看某工程的最优轮与指标（文件名自解释）
ls work_dirs/<ex>/model/

# 找全部工程的最佳 val 指标
for d in work_dirs/*/model; do ls "$d" | grep '^epoch' | sed "s|^|$d/ |"; done

# 续训：ckpt_path 在模型代码里配置（main.py 无直接参数）；last.ckpt 即为续训入口
python -c "
from lightning.pytorch.utilities.cloud_io import load
ck = load('work_dirs/<ex>/model/last.ckpt')
print(ck['epoch'], 'epochs done')"
```

## 验证命令

```bash
grep -n "ModelCheckpoint" -A 11 train_test/trainer.py   # 命名与监控的权威定义
grep -n "def get_path" -A 12 train_test/tester.py        # 测试挑选逻辑
```
