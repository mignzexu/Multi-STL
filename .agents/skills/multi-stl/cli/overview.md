# ③ 终端使用说明 — 快速开始（L1）

命令骨架：

```bash
python main.py (--train | --test) -ex <实验名> [选项...]
```

## 5 条最常用命令

```bash
# 1. 训练：默认 gsta 模型 + weatherbench 数据集，单卡 0
python main.py --train -ex my_exp -gpus 0

# 2. 换模型/数据配置（键与配置名见 modules/）
python main.py --train -ex exp2 -mod msradar -dc wind_3s -gpus 0 -e 50

# 3. 多卡层分配（2卡示例，读取模型目录下 layer_p.json 的策略 1）
python main.py --train -ex exp3 -mod gsta -dc wind_3m -b 4 --gpus "0,1" -lp 1 --num_workers 0

# 4. 测试（自动读 obj_config.json 最优 ckpt；--save 落盘预测）
python main.py --test -ex my_exp -b 8 --save

# 5. 可视化
python visualization.py -ex my_exp [--contrast | --input | --gif] [-pd 输出目录]
```

## 路由（L2）

| 需求 | 读 |
|---|---|
| 参数怎么填、多卡层分配/精度/加载器调优 | `train.md`（机制详见 `../modules/layer_parallel.md`） |
| 测试行为、可视化、看结果 | `test_vis.md` |
| 命令报错/卡住 | `troubleshooting.md` |
| 产物文件是什么意思 | `../artifacts/overview.md` |

## 运行前三查（AI 会话必看）

1. `-ex` 是否与 `work_dirs/` 里现有工程重名？（重名 = 交互阻塞）`ls work_dirs/`
2. 有没有带 `-sc`？（= GPU 占卡器，manual 模式阻塞等 stdin）
3. `--gpus` 与 `-lp` 匹配吗？（单卡切勿传 `-lp 1+`，否则触发 `input()` 阻塞等待回车/`n`；多卡确保提供卡数 ≥ 策略所需最大分配编号）

## 验证命令

```bash
python main.py --help          # 全部参数（以代码为准）
ls work_dirs/                  # 现有工程名，避免重名
nvidia-smi                     # 可用 GPU
```
