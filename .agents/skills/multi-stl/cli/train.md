# 训练命令详解（L2）

参数表以 `main.py` 的 argparse 为准（README 参数表不完整，且部分说明过时）。

## 参数全表（按 main.py 顺序）

### 基本配置
| 参数 | 默认 | 说明 |
|---|---|---|
| `--ex_name` / `-ex` | `test` | 实验名 → `work_dirs/<ex>/`。**勿与现有工程重名** |
| `--load_model` / `-mod` | `gsta` | 模型键，26 个见 `../modules/instrument.md` |
| `--dataset` / `-ds` | `weatherbench` | `SDweather`（大写）/ `weatherbench`；`sevir` 未实现 |

### 运行模式
| `--train` / `--test` | False | 可同给（先训后测）；都不给报错 |

### 训练与硬件
| `--batch_size` / `-b` | 32 | 批次大小（单进程直接使用，无多卡均分） |
| `--epoch` / `-e` | 200 | 训练轮数 |
| `--gpus` | None | 物理 GPU：`"0"` / `"0,3"` / `"2,1"` / `"all"`；None=CPU；中文逗号自动兼容 |
| `--seed` | 42 | `seed_everything(seed, workers=True)` |
| `--save_grad` | None | 预留 |
| `--save_config` / `-sc` | False | ⚠️ **GPU 占卡器**，不是存配置；manual 模式阻塞等 `go`，AI 禁用 |

### 配置选择
| `--data_config` / `-dc` | `test` | 数据配置名 = `dataset/*/configs/<dc>.json` |
| `--model_config` / `-mc` | None | 模型配置名；新式模型（gvbf/sbflow/drift/分段式）需要 |
| `--train_stage` / `-ts` | `Stage1` | `Stage1` / `Stage2`（分段式模型用） |
| `--prework` | `manual` | 仅 `manual`/`default`（test2 来源确认方式；**不是工程名**） |
| `--layer_parallel` / `-lp` | `"0"` | 层分配策略编号（读模型目录 `layer_p.json`）：`"0"` 单卡，`"1"`+ 多卡；单卡下传非 `"0"` 会触发 `input()` 确认 |

### 路径与保存
| `--work_dirs` / `-wd` | `work_dirs` | 工程根目录 |
| `--data_dir` | `/scratch/mingze/data` | 数据根目录（布局见 `dataset/data.txt`） |
| `--save_mode` | `manual` | 占卡器模式 `manual`/`auto`（配合 `-sc`） |
| `--test_interval` | 1 | 测试间隔 |
| `--save_interval` | 100 | 测试落盘抽样间隔（写入 configs，test_step 用） |
| `--save` | False | 测试时保存预测到 `outputs/` |

### DataLoader
| `--num_workers` | 1 | mmap 数据先 0，稳定后再 1、2 |
| `--prefetch_factor` | 2 | 每 worker 预取 batch 数（workers>0 生效） |
| `--persistent_workers` | True | worker 常驻 |

### 精度与梯度累积
| `--precision` | `32-true` | `16-mixed` / `bf16-mixed` |
| `--accumulate_grad_batches` | 1 | 梯度累积 |

## GPU 与多卡层分配机制（`--gpus` + `-lp`）

```
--gpus "0,3"  →  CUDA_VISIBLE_DEVICES="0,3"  （import torch 之前！物理卡0→cuda:0，物理卡3→cuda:1）
--gpus "2,1"  →  CUDA_VISIBLE_DEVICES="2,1"  （物理卡2→cuda:0，物理卡1→cuda:1）
--gpus all    →  不设环境变量（全部可见）
--gpus None   →  CUDA_VISIBLE_DEVICES="-1"   （CPU）
-lp 0         →  单卡模式（默认，所有层留在主卡）
-lp 1         →  读模型目录 layer_p.json 策略 "1"，按 1-based 分配编号映射到 --gpus 顺序
```

`CUDA_VISIBLE_DEVICES` 由 `main.py` 在 `import torch` **之前**设置——所以
**不要**在命令前手动 export 它们与 `--gpus` 混用（会被覆盖）。层分配细节见 `../modules/layer_parallel.md`。

## 常用配方

```bash
# 单卡 + 混合精度 + 梯度累积（省显存）
python main.py --train -ex exp --gpus 0 --precision bf16-mixed --accumulate_grad_batches 4

# 2卡层分配（gSTA 试点，分配编号 1->物理卡0，2->物理卡1；换 "0,3" 或 "2,1" 同理）
python main.py --train -ex gsta_w3m -mod gsta -ds weatherbench -dc wind_3m -b 4 -e 200 --gpus "0,1" -lp 1 --num_workers 0

# 3卡层分配（选用 layer_p.json 策略 2）
python main.py --train -ex gsta_3gpu -mod gsta -dc wind_3m -b 4 --gpus "0,2,5" -lp 2 --num_workers 0

# 纯 CPU 冒烟
python main.py --train -ex smoke -e 1 -b 1
```

## 验证命令

```bash
python main.py --help
grep -n "add_argument" main.py | head -40
```
