# 测试与可视化（L2）

## 测试：`python main.py --test -ex <工程名> [-b 8] [--save]`

**配置以 `work_dirs/<ex>/obj_config.json` 为准**（训练时的完整快照）。CLI 仅覆盖：

```
batch_size / accelerator / gpus / gpu_count / layer_parallel
```

注：测试时 `-lp` 默认为 `"0"`（单卡）；若测试阶段仍需多卡层分配，需在测试命令显式传 `--gpus "0,1" -lp 1`（支持任意换卡组合如 `--gpus "2,1" -lp 1`）。

所以：训练后改数据、改模型超参，对已有工程的测试**无效**——要重训。
（test2 模型额外允许覆盖 prework/work_dirs/obj_dir/data_dir。）

流程：加载快照 → 测试数据集 → 重建模型 → `model/` 下第一个 `epoch*` ckpt →
lightning test → `result.json`（+ `--save` 时 `outputs/`）。

`--save` 的抽样行为：`global_lab % save_interval == 0` 的 batch 取第一个样本
（save_interval 来自数据配置 JSON，默认如 100）——**不是全部样本都落盘**，
out_data.npy 的 N 通常远小于测试集。

产物字段解读见 `../artifacts/`。

## 可视化：`python visualization.py`

| 参数 | 默认 | 说明 |
|---|---|---|
| `--ex_name` / `-ex` | `TAU_wind`（注意非空默认） | 工程名，读其 obj_config.json + outputs/ |
| `--work_dir` / `-wd` | `work_dirs` | 工程根 |
| `--point_dir` / `-pd` | None | 输出目录；None → `<工程>/vis/` |
| `--input` | False | 只画输入序列 |
| `--contrast` | False | 预测 vs 真实对比 |
| `--gif` | False | 输出 GIF 动画 |

依赖链：`obj_config.json`（取数据配置）→ 重建 test DataLoader（标准化的
`metric_params`）→ `outputs/` 预测 → 按数据集选画笔（SD_Painter / vis_WB）。
**先 `--test --save` 再可视化**（需要 outputs/；`--input` 模式除外）。

注：README 提到的 `look.py`（查 .npy 形状）在当前仓库**不存在**，用
`python -c "import numpy as np; a=np.load('x.npy', mmap_mode='r'); print(a.shape)"`。

## 组合示例

```bash
# 训练 → 测试存预测 → 对比可视化
python main.py --train -ex v1 -mod gsta -dc wind_3s -gpus 0 -e 10
python main.py --test -ex v1 -b 8 --save
python visualization.py -ex v1 --contrast

# 只看某工程 GIF，输出到自定义目录
python visualization.py -ex v1 --gif -pd ./v1_gif
```

## 验证命令

```bash
grep -n "add_argument" visualization.py
ls work_dirs/<ex>/outputs/ 2>/dev/null || echo "尚未 --save"
```
