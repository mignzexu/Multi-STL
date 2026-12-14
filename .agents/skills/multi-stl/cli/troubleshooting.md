# 排错手册（L2）— 症状 → 原因 → 解法

按症状查表；每条附定位方法。都不是框架 bug，是约束/机制使然。

## 卡住类

| 症状 | 原因 | 解法 |
|---|---|---|
| 训练启动前永久等待，提示"是否替换？(y/n)" | `-ex` 与 `work_dirs/` 现有工程重名，`input()` 交互 | 换新 `-ex` 名；先 `ls work_dirs/` 查重 |
| 打印 "Manual standby..." 后无响应 | 带了 `-sc`，占卡器 manual 模式等 stdin `go` | 非交互去掉 `-sc`；卡住时可输入 `go` 放行 |
| 打印 `[LayerParallel] 当前为单卡/CPU，但指定了多卡策略` 后等待输入 | 单卡/CPU 传了 `-lp 1+`，触发 `input()` 确认 | 按回车忽略 `-lp` 走单卡，或输入 `n` 停止；AI 会话单卡下传默认 `-lp 0` |

## 启动即报错类

| 报错 | 原因 | 解法 |
|---|---|---|
| `数据配置的 metrics 需包含 'mse'` | 数据配置 JSON 的 metrics 缺 mse | 编辑 `dataset/*/configs/<dc>.json` 加 `"mse"` |
| `FileNotFoundError: .../layer_p.json` 或 `KeyError`（`-lp 1+`） | 该模型/阶段目录缺 `layer_p.json`、策略编号不存在或 `--gpus` 卡数少于策略所需最大分配编号 | 参考 `models/SimVP_gSTA/layer_p.json` 补齐配置，或增加 `--gpus` 卡数（详见 `../modules/layer_parallel.md`） |
| `未找到数据集配置文件: ...json` | `-dc` 名与配置文件不对应 | `ls dataset/<ds>/configs/*.json` 后重选 |
| `not implemented`（模型） | `-mod` 键未注册 / 拼错 | 验证命令查注册表；未注册目录见 `../modules/instrument.md` |
| `dataset not implemented` | `-ds sevir`（无实现） | 用 SDweather / weatherbench |
| `工程<ex>已存在；Test2 禁止覆盖` | test2 模型 + 重名 | 换 `-ex` |

## 数据/加载类

| 症状 | 原因 | 解法 |
|---|---|---|
| mmap 数据加载崩溃/死锁 | num_workers 与 mmap 不兼容 | `--num_workers 0`，稳定后再加 |
| DataLoader worker 每轮重建慢 | persistent_workers 未生效 | 保持默认 True；确认 workers>0 |
| 数据路径错误 / ENOENT | `--data_dir` 不符布局 | 对照 `dataset/data.txt`；默认 `/scratch/mingze/data` |

## 显存类

| 症状 | 解法 |
|---|---|
| CUDA out of memory | 依次：`-b` 减半 → `--precision bf16-mixed` → `--accumulate_grad_batches` 补偿 → 配 `layer_p.json` 并用 `--gpus "0,1" -lp 1` 分层到多卡 |
| 想训练时 GPU 被占 | 占卡器机制（`-sc` + `--save_mode`）是抢卡工具，详见 `../modules/utils.md` |

## 多段训练类

| 报错 | 原因 | 解法 |
|---|---|---|
| `source and current stage disagree on ...` | 阶段2数据配置与来源工程不一致 | 改回与 `work_dirs/<来源>/obj_config.json` 相同的变量/尺寸配置 |
| `must contain exactly one best epoch checkpoint` | 来源工程 model/ 有多个 epoch ckpt | 只留最优一个（正常 save_top_k=1 会自动管理） |
| `project changed while being loaded` | 加载期间来源文件被改（sha256 校验） | 检查是否并发写了来源工程 |
| `prework 只能为 manual 或 default` | 把工程名传给了 `-prework` | `-prework` 只选确认方式；来源工程在 Stage2 模型配置里 |

## 验证命令

```bash
# 交互点与报错文案的权威位置
grep -rn "input(\|raise ValueError\|raise NotImplementedError" main.py Instrument/ models/Model_system.py | head -30
```
