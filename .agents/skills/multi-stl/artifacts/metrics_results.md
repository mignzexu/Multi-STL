# metrics.json / result.json / outputs/（L2）

三个文件共享同一套指标 schema，由 `utils/metrics_v2.py` 的 Recorder 写入。

## metrics.json — 逐 epoch 历史

顶层键 = epoch 数（字符串，从 1 起）：

```json
{
  "1": {
    "time": "2026-06-30 10:32:55",
    "train": {"loss": 0.0947, "lr": 0.005},
    "valid": {
      "loss": 0.0868,
      "w10": {                      // 每个 out_category 一块
        "mae": 1.228, "mse": 3.105, "rmse": 1.762,
        "csi": [0.883, 0.797, 0.719],   // ← 数组：按 threshold 顺序
        "pod": [0.933, 0.901, 0.810],
        "far": [0.057, 0.126, 0.135],
        "hss": [0.825, 0.850, 0.827]
      }
    }
  }
}
```

- `train.loss / valid.loss` 是标准化空间的 loss；各变量指标是**物理量纲**
- 写入时机：每轮 `on_train_epoch_end` 统一保存（该轮 train/valid 齐全）
- 分类指标（csi/pod/far/hss）由 `metrics` 里的 `"cvm"` 生成，长度 =
  该类别 `threshold` 数组长度，一一对应

## result.json — 测试汇总

`--test` 完成后由 `Recorder.test_step → save_result` 写入。结构 = 上例的
`valid` 去掉外层 loss：`{"w10": {mae, mse, rmse, csi[], pod[], far[], hss[]}}`。
多类别时并列多个变量块。

## outputs/ — 预测落盘（`--test --save`）

| 文件 | 内容 |
|---|---|
| `out_data.npy` | 抽样预测，`[N, T, C, H, W]`，**物理量纲**（已 de_standardizing） |
| `out_label.json` | 与 N 对应的 `data_idx` 列表（样本索引，非标签值） |

抽样规则：`lab % save_interval == 0` 的 batch 取第一个样本
（save_interval 来自数据配置，如 wind_3s=100）→ N ≈ 测试样本数 / save_interval。
`visualization.py` 直接消费这两个文件。

## 常用读取

```python
import json, numpy as np

# 训练/验证曲线
m = json.load(open('work_dirs/<ex>/metrics.json'))
epochs = sorted(m, key=int)
tl = [m[e]['train']['loss'] for e in epochs]
vl = [m[e]['valid']['loss'] for e in epochs]
best = min(epochs, key=lambda e: m[e]['valid']['loss'])

# 测试结果
r = json.load(open('work_dirs/<ex>/result.json'))
print(r['w10']['mae'], r['w10']['csi'])

# 预测形状
a = np.load('work_dirs/<ex>/outputs/out_data.npy', mmap_mode='r')
print(a.shape, a.dtype)
```

## 验证命令

```bash
python -c "import json; m=json.load(open('work_dirs/<ex>/metrics.json')); print('epochs:', len(m))"
grep -n "save_result\|save_process\|metrics.json\|result.json" utils/metrics_v2.py
```
