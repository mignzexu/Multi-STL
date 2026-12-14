# main.py — 入口层（L2）

单入口脚本，做四件事：解析 CLI、设置 GPU 环境、分发 train/test、管理工作目录。
完整参数表见 `cli/train.md`，本文讲**流程与时序**。

## `__main__` 执行时序（顺序敏感）

```
1. configs = create_args()          # argparse 全量参数
2. 规范化 --gpus：中文逗号"，"→","；"none"/"cpu"/""→None
3. 设置 CUDA_VISIBLE_DEVICES        # ★ 必须发生在 import torch 之前
   - gpus 为 None → CUDA_VISIBLE_DEVICES="-1"（纯 CPU）
   - gpus 为 "all" → 不设置（用全部可见卡）
   - 否则 → 设为指定卡号，如 "0,1"
4. import torch；torch.set_float32_matmul_precision("high")
5. 写 configs.accelerator / gpu_count / gpu_id（固定单进程，Lightning devices=1）
6. seed_everything(seed, workers=True)
7. import Instrument / train_test   # 延迟导入，避开 torch 前的环境问题
8. --train 与 --test 都没给 → 报错；可同时给（先训练后测试）
```

**对 AI 的含义**：改 GPU 必须通过 `--gpus` 与 `-lp` 传参，不要在代码里
直接 `os.environ["CUDA_VISIBLE_DEVICES"]=...` 之后又 import torch——时序在
`__main__` 里已经固定。

## train() 流程

```
1. obj_dir = work_dirs/<ex_name>
2. 目录处理：
   - 不存在 → 创建
   - 已存在且模型是 test2 → 直接 ValueError（禁止覆盖）
   - 已存在 → input("是否替换？(y/n)")  ★ 交互阻塞，AI 会话用新 ex_name
3. Dataset_Instrument 加载 train / valid 两个数据集（train 模式注入数据配置）
4. Model_Instrument(mode='train') 创建模型类并注入模型配置
5. 无条件写 obj_config.json（vars(configs) 全量快照）
6. 若 -sc：启动 GPU 占卡器（见 utils.md，manual 模式阻塞等 "go"）
7. Trainer(...).train() → lightning trainer.fit（on_fit_start 触发 LayerParallel）
```

## test() 流程

```
1. 读 work_dirs/<ex>/obj_config.json → argparse.Namespace（★ 配置以此为准）
2. CLI 仅覆盖：batch_size / accelerator / gpus / gpu_count / layer_parallel
   （test2 模型额外覆盖 prework / work_dirs / obj_dir / data_dir）
3. Dataset_Instrument(mode='test') → 加载测试集（不注入配置）
4. Model_Instrument(mode='test') → 不注入模型配置（快照里已有）
5. Tester(...).test() → 按 model/ 下 epoch* 开头的 ckpt 执行 lightning test（on_test_start 触发 LayerParallel）
```

工程不存在时直接报错：`工程<ex_name>不存在,请先训练或更换工程名`。

## 验证命令

```bash
# 参数与默认值（以代码为准，README 参数表不完整）
python main.py --help
# 交互阻塞点的位置
grep -n "input(" main.py
# obj_config.json 的写入点
grep -n "obj_config" main.py
```
