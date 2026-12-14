# Instrument/ — 工厂层（L2）

按名称动态导入模型/数据集并把配置注入 `configs` 命名空间。**这是模型和数据集的
唯一注册表**，与根 README 的清单有出入，以本文 + 验证命令为准。

## Model_Instrument（models.py）

`-mod <键>` 走 if/elif 链（小写匹配）。当前注册 **26 个唯一键**，三种形态：

| 形态 | 注册键 | 说明 |
|---|---|---|
| 旧式：`Config()` 无参 + `Model` 类 | gsta, msradar, stpanet, convlstm, e3dlstm, mau, mim, mmvp, predrnnpp, phydnet, poolformer, predrnn, predrnnv2, simvp_incepu, swinlstm, tau | 不支持 `-mc`，配置写死在 Config 类 |
| 新式：`Config(model_config)` 单参 | gvbf, sbflow, drift, prediff, wind, diffwind | 支持 `-mc <名>` 选配置 |
| 分段式：`Config(model_config, train_stage)` + `resolve_model(configs)` | archesweathergen, ladcast, tianxing_s2s, test2 | 按 `-ts Stage1/Stage2` 分发到不同 Model 实现，多段训练用 |

**重复注册警告**：`prediff / predrnn / predrnnv2 / simvp_incepu / swinlstm / tau`
在文件里出现**两次**（一次旧式、一次新式）。if/elif 先到先得，**前段的旧式分支生效**。
修改这些模型时先 grep 确认生效分支。

**未注册的模型目录**：`models/` 下 CasCast、CEF、DiffCast、DuoCast、SSLDM_ISI、
WeatherRF 有完整的 System 适配代码但**没有 CLI 键**——它们作为组件被其他模型
import（如 `CasCast_model` 被 ArchesWeatherGen/WIND/WeatherRF 复用）。

`mode='train'` 时才注入模型配置；`mode='test'` 不注入（依赖 obj_config.json 快照）。

## Dataset_Instrument（datasets.py）

`-ds <名>` 分发（区分大小写，SDweather 大写开头）：

| 名称 | 实现状态 | `-dc` 缺省兜底 |
|---|---|---|
| `SDweather` | ✓ | `config2` |
| `weatherbench` | ✓ | `test` |
| `sevir` | ✗ main.py choices 里有，但会 `NotImplementedError` | — |

`load_dataset(mode)`：`train` 模式先读 `dataset/<名>/configs/<dc>.json` 注入配置，
再按 mode 构造 `train_data / valid_data / test_data`。加载器内部会按需返回
`(history, target[, metadata])` 的 Dataset。

## standardizer.py

`Load_Standardizer(configs)` → 按 `std_method` 造 `Z_Score` / `Z_Score_SD`；
提供 `data_params()`（训练拟合）与 `metric_params()`（指标反标准化用参数）。
System 基类在构造时调用。

## 验证命令

```bash
# 全部注册键（去重）
grep -oP "model_name == [\"']\K[a-z0-9_]+" Instrument/models.py | sort -u
# 查重复注册（同名出现两次即重复）
grep -oP "model_name == [\"']\K[a-z0-9_]+" Instrument/models.py | sort | uniq -d
# 某个键的生效分支
grep -n "model_name == \"gvbf\"" -A 8 Instrument/models.py
```
