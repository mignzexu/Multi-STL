# 进阶（L2）— 多段训练 / 冻结骨干 / 分段式模型

场景：先训练模型 A（阶段1），再以 A 为**冻结骨干**训练新增模块（阶段2）。
仓库有两套机制，**新模型用 stage_sources**，test2 是机制原型与文档。

## stage_sources.py（现行机制，推荐）

使用者：ArchesWeatherGen / LaDCast / TianXingS2S / DuoCast / SSLDM_ISI /
WeatherRF / DiffWind / CasCast。用法（以 DuoCast 为例 grep 可见）：

```python
from ..stage_sources import FrozenStage, read_source, verify_source

project, source_cfg, ckpt, signature = read_source(
    configs, configs.source_project, "backbone", match_sequence=True)
verify_source(project, ckpt, signature, "backbone")   # 加载前后校验 sha256
backbone = FrozenStage(...)                            # 冻结包装，forward 直通
```

read_source 的强校验（任何一条不过直接报错）：

- 来源必须是 `work_dirs/` 下的工程名（防路径逃逸）
- `in_category / out_category / img_size / std_method / std_params`
  （match_sequence=True 时加 `total_seq`）与当前配置**完全一致**
- `model/` 下**恰好一个** `epoch*.ckpt`（多了少了都报错——所以阶段1工程要干净）
- config 与 ckpt 的 sha256 签名在加载期间不得变化

## test2 原型（机制样例 + 文档）

`models/test2/`：两三层卷积的占位网络，专用于调试多段机制。其 README 是
test2 机制的权威文档。要点：

- `-ts Stage1 / Stage2` 选阶段；`-mc` 选配置（Stage2 的 ft 配置注入
  `freeze_pretrained / pretrained_choice(best|last) / pretrained_strict` 等）
- `-prework` **只有 `manual` / `default` 两个值**，仅控制来源工程确认方式
  （★ 根 README 旧示例 `-prework t2_s1` 已失效，传工程名会被 argparse 拒绝）
- 来源工程名由 Stage2 配置里的默认表确定；`ModelLoader` 加载 ckpt 时自动剥
  Lightning 的 `model.` 前缀，兼容裸 state_dict；可载入键数为 0 直接报错
- 自检：`python -m models.test2.model`（不依赖数据集）

## 分段式注册模式

多段模型的 Instrument 注册用 `resolve_model(configs)` 按 `train_stage` 分发：

```
models/<Name>/
├── Model.py 或 Stage1/ + Stage2/   # 每阶段独立 System 子类
├── config.py                        # Config(config_name, train_stage) 双参
└── __init__.py                      # resolve_model(configs) 按 stage 返回类
```

参考 `models/test2/`（Stage1/Stage2 目录 + Config + resolve_model）。

## 冻结、优化器与多卡分层

- 只把可训练参数给优化器（`filter(lambda p: p.requires_grad, ...)`）；
  冻结骨干在整个训练期保持 `eval()`
- **多卡层分配**：框架固定单进程，无 DDP unused-parameters 问题。多阶段模型如需跨卡，在具体阶段目录（如 `Stage1/`、`Stage2/`）配各自的 `layer_p.json`（详见 `../modules/layer_parallel.md`）
- 阶段2的数据配置输入变量须与骨干一致（read_source 会校验，形状不匹配
  在前置判定报错）

## 验证命令

```bash
# stage_sources 的使用者
grep -rl "stage_sources import" models/
# 强校验逻辑
sed -n '1,60p' models/stage_sources.py
# test2 机制自检（无需数据）
python -m models.test2.model
# test2 权威文档
sed -n '1,60p' models/test2/README.md
```
