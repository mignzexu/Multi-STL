# utils/ — 工具库（L2）

`utils/__init__.py` 统一导出：`Logger`、`Recorder`、`train_config`、
`save_loger`、`config_update`、`Z_Score`、`Z_Score_SD`。

## cfg_up.py — config_update（配置合并的实现）

```python
def config_update(configs, new_data):
    for k, v in new_data.items():
        setattr(configs, k, v)
```

对 `argparse.Namespace` 动态 setattr。三层配置合并（CLI → 数据集 JSON →
模型 Config）全部经它完成；同名键后注入者覆盖前者。

## metrics_v2.py — Recorder（现行指标记录）

- 构造时校验 `threshold` 数量与 `out_category` 数量一致，否则报错
- 累加器：每类别 `scalar_sums/scalar_counts`（mae/mse/rmse）+ `cvm_counts`
  （每类别每阈值的 tp/fp/fn/tn）——**sum/count 式**，天然支持多卡 all_reduce
- `register_epoch` / `train_step(loss, lr)` / `valid_step(loss, metrics)` 由
  System hooks 调用；`metrics_statistics()` 产出各类别指标字典
- `test_step()` → `save_result()` 写 **result.json**（测试汇总）
- `save_process()` 写 **metrics.json**（逐 epoch 历史，注意在工程根目录）
- `metrics` 里的 `cvm` 展开为 csi/pod/far/hss 四组（每阈值一个值，按序对应
  `threshold` 数组）

## log.py — train_config：GPU 占卡器（⚠️ 不是日志器）

名字有误导性，实际是**显存占位工具**：分配 `free - reserve` 的显存块占住 GPU，
防止别人抢卡，训练启动前释放。

- `mode="manual"`：`guard_manual()` 阻塞循环，**等 stdin 输入 `go`** 才继续
- `mode="auto"`：持有显存直到达到 `release_threshold_gb` 并保持
  `release_delay_seconds` 后自动释放
- 入口：main.py 里 `-sc/--save_config` + `--save_mode` 触发 → `save_loger()`
  先 `guard_until_release()` 再 `release()`
- **AI/非交互会话禁用 `-sc`**（manual 会永久阻塞）

## cfg.py — Logger（遗留，主流程不调用）

格式化 txt 训练日志（`log.txt`，双栏配置 + 指标表格 + test 回填）。当前
train/test 主流程**不再调用**它；`work_dirs` 里看不到 log.txt 是正常的
（仓库根的 `t2_s1.log` 等是 shell 重定向的 stdout）。`__main__` 演示块引用的
`process/train_metrics.json` 是旧版目录结构，现行产物在工程根目录
（见 `artifacts/`）。

## std_method.py — 标准化

`Z_Score`（通用）与 `Z_Score_SD`（SDweather 专用变体）：`data_params()` 拟合
均值/方差，`de_standardizing(x, "metric")` 反标准化到物理量纲。数据配置的
`std_method` 键决定用哪个；`None` 表示不标准化。

## 验证命令

```bash
# 占卡器入口与阻塞点
grep -n "def guard_manual\|input\|readline\|go" utils/log.py
# Recorder 落盘文件名
grep -n "metrics.json\|result.json\|save" utils/metrics_v2.py
# 统一导出
cat utils/__init__.py
```
