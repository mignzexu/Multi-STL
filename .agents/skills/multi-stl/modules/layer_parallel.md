# 多卡层分配机制 — LayerParallel（L2）

框架固定为**单进程**（Lightning `devices=1`，已移除 DDP/FSDP/DeepSpeed），多卡显存扩展由
`models/Model_system.py` 内置的 `LayerParallel` 类承担：按模型目录下的 `layer_p.json`
将模型不同子层分配到多张 GPU，前向/反向由 hook 自动跨卡搬运张量。

## 核心机制

1. **执行时机**：`System.__init__` 构造 `self.layer_parallel = LayerParallel(self)`，
   在 Lightning `on_fit_start()` / `on_test_start()`（模型迁到主卡并加载权重之后）调用
   `self.layer_parallel.apply()`。
2. **配置文件位置**：每个具体模型目录（多阶段模型则是具体阶段目录，如 `models/test2/Stage1/`、
   `models/test2/Stage2/`）下**有且仅有一个** `layer_p.json`，按 `type(self)` 所在目录自动定位。
3. **策略编号（`-lp` / `--layer_parallel`，默认 `"0"`）**：
   - `"0"`：单卡模式（所有层留在主卡；即使模型目录尚未建 `layer_p.json` 也直接放行）；
   - `"1"`, `"2"`, ...：读取 `layer_p.json` 中对应编号的多卡切分策略。
4. **1-based 分配编号 ↔ 实际物理 GPU 自适应映射**：
   - 规则里的 `slot` 使用从 `1` 开始的抽象分配编号（`1, 2, 3, ...`），与具体物理卡号解耦；
   - `main.py` 在 `import torch` 前将 `--gpus` 写入 `CUDA_VISIBLE_DEVICES`，CUDA 按输入顺序从
     `cuda:0` 重排，因此：
     - 分配编号 `s` → 物理卡 `gpus[s - 1]` → 进程内 `cuda:(s - 1)`
   - 示例：同一份 2 卡策略（`slot: 1 / 2`）：
     - `--gpus "0,3" -lp 1` → 分配编号 `1` 落到物理卡 `0`（`cuda:0`），`2` 落到物理卡 `3`（`cuda:1`）；
     - `--gpus "2,1" -lp 1` → 分配编号 `1` 落到物理卡 `2`（`cuda:0`），`2` 落到物理卡 `1`（`cuda:1`）。
5. **Hook 搬运**：
   - 整网先移至 `default_slot`（默认 `1`），再按 `rules` 将匹配子模块 `.to(dev)` 并挂
     `forward_pre_hook`（自动把输入张量搬到该层所在卡）；
   - 顶层 `self.model` 挂 `forward_hook`，统一将最终输出送回主卡（分配编号 `1` / `cuda:0`），
     确保 `System` 的 loss、反标准化和 `Recorder` 全部在主卡计算。
6. **单卡 + 非 `"0"` 策略交互确认（训练与测试一致）**：
   - 若当前仅检测到单卡或 CPU，却指定了 `-lp 1` 等多卡策略，`LayerParallel` 会暂停并等待 `input()`：
     - **直接按回车（空输入）**：忽略 `-lp`，回退为 `"0"`（所有层放单卡）继续；
     - **输入 `n`**：直接抛出 `ValueError` 停止；
     - **其他输入**：循环重问，直到输入回车或 `n`。
   - ⚠️ **AI / 非交互会话注意**：单卡环境下务必保持 `-lp 0`（默认），不要传 `-lp 1+`，否则阻塞。

## `layer_p.json` 格式与切片语法（以 `gSTA` 试点为例）

文件：`models/SimVP_gSTA/layer_p.json`（保留 `nn.Sequential` 结构不拆变量，旧 checkpoint 100% 兼容）：

```json
{
    "0": {
        "description": "单卡模式：所有层统一留在主卡",
        "mode": "single"
    },
    "1": {
        "description": "2卡层分配示例",
        "default_slot": 1,
        "rules": [
            {"module": "enc", "slot": 1},
            {"module": "hid.enc[0:4]", "slot": 1},
            {"module": "hid.enc[4:8]", "slot": 2},
            {"module": "dec", "slot": 1}
        ]
    },
    "2": {
        "description": "3卡层分配示例",
        "default_slot": 1,
        "rules": [
            {"module": "enc", "slot": 1},
            {"module": "hid.enc[0:3]", "slot": 1},
            {"module": "hid.enc[3:6]", "slot": 2},
            {"module": "hid.enc[6:8]", "slot": 3},
            {"module": "dec", "slot": 1}
        ]
    }
}
```

- `module` 支持精确路径（如 `"enc"`、`"hid.enc.0"`、`"dec"`）以及 `nn.Sequential` / `nn.ModuleList`
  切片语法（如 `"hid.enc[0:4]"`、`"hid.enc[4:]"`）。
- 全部 17 个经典时空基线模型（`SimVP_gSTA`、`SimVP_IncepU`、`PoolFormer`、`STPANet`、`TAU`、`MSRadar`、`ConvLSTM`、`E3DLSTM`、`MAU`、`MIM`、`MMVP`、`PerdRNNpp`、`PhyDNet`、`PredRNN`、`PredRNNv2`、`SwinLSTM`、`SwinLSTM_B`）均已移除旧 `_get_layer_groups` 代码并配置 `layer_p.json`；其余生成式/多阶段模型在 `-lp 0` 下默认单卡运行，可按需补 `layer_p.json`。

## 使用命令

```bash
# 2卡训练（分配编号1->0卡，2->1卡；换 "0,3" 或 "2,1" 无需改 json）
python main.py --train -ex gsta_w3m -mod gsta -ds weatherbench -dc wind_3m -b 4 -e 200 --gpus "0,1" -lp 1 --num_workers 0

# 2卡测试（CLI 显式传 -lp；不传 -lp 则默认 0 单卡）
python main.py --test -ex gsta_w3m -b 4 --gpus "2,1" -lp 1 --num_workers 0 --save
```

## 验证命令

```bash
# 查看 LayerParallel 实现
sed -n '60,160p' models/Model_system.py
# 查看 gSTA 示例配置
cat models/SimVP_gSTA/layer_p.json
```
