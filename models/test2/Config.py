"""阶段配置路由和 JSON 读写工具。

阶段配置只描述当前阶段的网络与优化器；来源工程的配置由 ModelLoader
从该工程自己的 obj_config.json 读取。这里不扫描历史工程，也不恢复权重。
"""

import json
import os
from pathlib import Path


def stage_name(value):
    """把 CLI 中的阶段别名统一为目录名，例如 1、stage1 -> Stage1。

    增加 Stage3 时必须同时扩充本映射和项目 Model.py 的训练类路由。
    此映射处理当前训练阶段，不负责解释 sources 字典中的来源别名。
    """
    aliases = {"1": "Stage1", "stage1": "Stage1", "2": "Stage2", "stage2": "Stage2"}
    try:
        return aliases[str(value).lower()]
    except KeyError:
        raise ValueError(f"Unknown Test2 stage {value!r}; choose Stage1 or Stage2") from None


class Test2_Config:
    """按阶段与配置名读取 JSON 模板，供一级模型索引合并到运行配置。"""

    def __init__(self, config_name=None, train_stage="Stage1"):
        """读取 Configs/<阶段>/<配置名>.json，不加载任何前阶段工程。"""
        stage = stage_name(train_stage)
        # 配置名省略或使用 default 时，都选择该阶段的 config_1。
        name = config_name or "config_1"
        if name == "default":
            name = "config_1"
        if not name.replace("_", "").isalnum():
            raise ValueError(f"Invalid configuration name: {name!r}")
        root = Path(__file__).parent / "Configs"
        path = root / stage / f"{name}.json"
        with path.open(encoding="utf-8") as handle:
            self.model_config = json.load(handle)
        # 记录规范化后的选择，便于当前工程保存自己的配置和后续测试路由。
        self.model_config.update(train_stage=stage, model_config=name)


def read_json(path):
    """原样返回 JSON 数据；默认工程名表读取后是普通字典。"""
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, value):
    """先写同目录临时文件再替换目标，避免默认表留下半份 JSON。

    PID 区分不同进程的临时文件；这不是多任务共享默认表的合并锁。
    调用方仍应协调并行修改，写入失败时异常会直接传给调用方。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        # 同一目录内替换，读者看到的是替换前或替换后的完整文件。
        temporary.replace(path)
    finally:
        # 成功替换后临时路径已不存在；异常退出时清理本次临时文件。
        temporary.unlink(missing_ok=True)
