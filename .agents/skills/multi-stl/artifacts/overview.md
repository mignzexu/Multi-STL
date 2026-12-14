# ④ 工程产物解读 — 目录地图（L1）

每个实验 = `work_dirs/<ex_name>/` 一个目录。真实结构（以 `gsta_w3s` 为例）：

```
work_dirs/<ex>/
├── obj_config.json    # 训练时的完整配置快照（测试模式的事实来源）
├── metrics.json       # 逐 epoch 训练/验证指标历史
├── result.json        # 测试评估汇总（--test 后出现）
├── model/             # checkpoint：epoch*-val_*.ckpt + last.ckpt
├── outputs/           # 测试预测落盘（--test --save 后出现）
│   ├── out_data.npy       # 抽样的预测 [N, T, C, H, W]（物理量纲）
│   └── out_label.json     # 对应样本的 data_idx
└── vis/               # visualization.py 的输出（跑可视化后出现）
```

## 生命周期

| 时点 | 产生的文件 |
|---|---|
| `--train` 启动 | `obj_config.json`（无条件，仅父进程写） |
| 每轮训练结束 | `metrics.json` 追加该 epoch；`model/` 按 val_mse 最优覆盖 + `last.ckpt` |
| `--test` 完成 | `result.json`；带 `--save` 时加 `outputs/` |
| `visualization.py` | `vis/`（或 `-pd` 指定目录） |

## 与 README 的差异（以本文为准）

- **`metrics.json` 在工程根目录**，README 说的 `process/` 子目录是旧版结构
  （极老工程里可能有 `process/`，现行代码不产生）
- **`result.json` README 未记载**，它是测试评估的正式产物
- **`log.txt` 不由主流程生成**——`utils/cfg.py` 的 Logger 是遗留手动工具；
  仓库根的 `t2_s1.log` 等是 shell 重定向的 stdout
- 老 checkpoint 文件名是 `epoch*-val_loss*.ckpt`，新代码是
  `epoch*-val_mse*.ckpt`（详见 `checkpoints.md`）

## 路由（L2）

| 你要做什么 | 读 |
|---|---|
| 查某实验当时用了什么配置 / 复现实验 / 多段溯源 | `config_snapshot.md` |
| 挑选/加载/解读 checkpoint | `checkpoints.md` |
| 画训练曲线 / 读测试指标 / 消费 outputs | `metrics_results.md` |

## 验证命令

```bash
ls work_dirs/<ex>/
python -c "import json; print(sorted(json.load(open('work_dirs/<ex>/metrics.json')).keys())[-3:])"
```
