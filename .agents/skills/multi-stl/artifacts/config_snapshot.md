# obj_config.json — 配置快照（L2）

`main.py` train 分支在模型/数据加载完成后、训练开始前写入
（`vars(configs)` 全量 JSON dump，UTF-8，缩进 4）。

## 字段的三层来源

快照 = CLI 参数 ∪ 数据集注入键 ∪ 模型注入键（后者覆盖前者）：

| 来源 | 典型键 |
|---|---|
| CLI（main.py argparse） | `ex_name / load_model / dataset / batch_size / epoch / gpus / layer_parallel / precision / data_dir / num_workers / ...` |
| 数据集 JSON（Dataset_Instrument 注入） | `train_range / valid_range / test_range / in_category / out_category / total_seq / test_seq / resolusion / img_size / data_stride / save_interval / metrics / threshold / std_method` |
| 模型 Config（Model_Instrument 注入） | `learning_rate / weight_decay / hidden_dim ...`（各模型自定义）+ 运行时补充的 `std_params / obj_dir / accelerator / gpu_count / gpu_id` |

## 测试时如何被使用

`main.py --test` 读它重建 `argparse.Namespace`，然后**仅**用 CLI 覆盖：
`batch_size / accelerator / gpus / gpu_count / layer_parallel`。
其余一律以快照为准——包括动态注入键（total_seq / threshold / std_params...）。

test2 模型特例：额外覆盖 `prework / work_dirs / obj_dir / data_dir`，
并把 `train=False / test=True` 置位。

## 典型用途

```bash
# 1. 查某实验的完整配置
python -m json.tool work_dirs/<ex>/obj_config.json | head -40

# 2. 复现实验：把快照键值回填成新命令（注意换 -ex 防重名）
python -c "
import json; c = json.load(open('work_dirs/<ex>/obj_config.json'))
print(f\"python main.py --train -ex rerun -mod {c['load_model']} -ds {c['dataset']} -dc {c['data_config']} -b {c['batch_size']} -e {c['epoch']}\")"

# 3. 多段训练溯源：阶段2快照里可查来源工程（各模型自包含 utils.py 中的 read_source 也读它）
python -c "import json; print(json.load(open('work_dirs/<ex2>/obj_config.json')).get('train_stage'))"
```

## 注意

- `std_params` 等运行时键在快照里是**训练机器上拟合的值**——换机器复现时
  数据分布不同会重新拟合，属预期
- 快照与 `dataset/*/configs/*.json` 的关系：快照是当时注入结果的定格，
  之后改 JSON 不影响旧工程

## 验证命令

```bash
python -c "import json; c=json.load(open('work_dirs/<ex>/obj_config.json')); print(len(c), 'keys'); print([k for k in c if k not in ('std_params',)])"
grep -n "obj_config" main.py        # 写入与读取的位置
```
