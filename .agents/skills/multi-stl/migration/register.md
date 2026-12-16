# 注册模型（L2）— 目录结构 / Config / Instrument 分支

前提：模型已按 System 契约改造（见 `adapt.md`）。本文把它接进 CLI。

> **边界提醒**：本文全部步骤只产生两类改动——`models/<YourName>/` 内的文件、
> `Instrument/models.py` 的一个 elif 分支。**不改任何其他文件**（含 main.py、
> Model_system.py、train_test/、utils/、dataset/ 及其他模型目录）。

## 第一步：目录结构与各文件职责（严格分工、完全自包含）

```text
models/<YourName>/
├── __init__.py        # 导出 Model 和 <X>_Config（多阶段导出 resolve_model）
├── Model.py           # 高度定制的 System 子类（只写训练/验证/推理/优化器与框架对接）
├── <name>_model.py    # 纯网络结构定义（主打 nn.Module 层与前向计算，禁止引用 origin/）
├── config.py          # 模型超参配置类
├── utils.py           # 可选：统一存放该模型所需的全部工具函数/兼容补丁/冻结加载器
├── loss.py            # 可选：自定义损失函数
└── layer_p.json       # 可选：多卡层分配策略表（多阶段模型放各自 Stage*/ 目录）
```

**职责边界硬要求**：
- `Model.py` 专管 System 定制逻辑，`<name>_model.py` 专管 `nn.Module` 网络层；需要任何辅助工具函数时，**新建当前模型目录内的 `utils.py` 统一存放，不要硬塞进前两者**；
- **禁止在 `models/` 顶层放公共 `.py`，禁止跨模型目录东引西引**；宁可各模型自己的 `utils.py` 存在重复，也要保证每个模型作为独立整体可随时单独优化或删除。
- 命名注意：注册键用小写（如 `yourname`），目录可用驼峰；`-mod` 匹配时 `lower()` 后比较。

## 第二步：模型超参数配置规范

- `config.py` 使用顶层硬编码字典 `CONFIGS`。
- 字典的键对应 CLI 参数 `-mc`，值为该方案的完整超参数字典。
- 每套配置必须完整、独立，可以直接阅读和修改。
- Config 类仅负责配置路由、默认配置选择和非法名称检查。
- 禁止根据数据集、输入输出变量、分辨率等自动推断配置。
- 禁止使用基础配置继承、差异配置覆盖、多层字典合并等方式。
- 不得将框架级参数放入模型配置。

```python
CONFIGS = {
    "config1": {
        "hid_S": 32,
        "hid_T": 256,
        "learning_rate": 5e-3,
        "optimizer": "adam",
        "scheduler": "cosine",
    },
    "config2": {
        "hid_S": 64,
        "hid_T": 512,
        "learning_rate": 1e-3,
        "optimizer": "adamw",
        "scheduler": "onecycle",
    },
}


class X_Config:
    def __init__(self, mc=None):
        mc = mc or "config1"
        if mc not in CONFIGS:
            raise ValueError(f"Unknown -mc {mc!r}")
        self.model_config = CONFIGS[mc].copy()
```

模型超参注入后，子类通过 `self.configs.<键>` 读取。

## 第三步：Instrument/models.py 注册

在 if/elif 链中加入对应的注册分支。

```python
elif self.model_name == "yourname":
    from models.YourName import Model, X_Config
    if self.mode == 'train':
        model_config = X_Config(getattr(self.configs, "model_config", None)).model_config
        self.configs = config_update(self.configs, model_config)
    self.model = Model
```

**注册前必须检查重复**——新分支加在链尾 `else` 之前，并确认键名唯一（见文末验证命令）。

多阶段模型的注册差异：`resolve_model(self.configs)` 替代 `Model`（按
`configs.train_stage` 动态选 Stage1/Stage2 实现），参考 `test2` /
`archesweathergen` 分支。

## 注册后自检

```bash
# 1. 键可解析（不启动训练）
python -c "
import argparse
from Instrument.models import Model_Instrument
ns = argparse.Namespace(load_model='yourname', model_config=None, train_stage='Stage1')
mi = Model_Instrument(ns, mode='test')
print('OK', mi.model)"
# 2. 迁移契约测试
python -m pytest models/tests/ -q
# 3. 一轮冒烟训练（新 ex_name，避免重名交互）
python main.py --train -ex yourname_smoke -mod yourname -e 1 -b 1 -gpus 0
```

## 验证命令

```bash
# 注册键查重（输出非空即有重复分支）
grep -oP "model_name == [\"']\K[a-z0-9_]+" Instrument/models.py | sort | uniq -d
# 新键已在链上
grep -n "yourname" Instrument/models.py
```
