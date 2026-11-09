"""Test2 一级入口：只选择当前阶段的训练框架。

Instrument 只索引到 Test2；Test2 再根据 train_stage 返回 Stage1 或 Stage2 的
Model(System) 类。来源阶段的选择、加载和网络连接均由当前阶段自己维护。
"""

from .Config import stage_name


def resolve_model(configs):
    """返回训练类本身，供公共 Trainer/Tester 用完整 configs 实例化。

    延迟导入所选阶段，路由函数自身不读来源工程、不加载 checkpoint。
    新增阶段时在这里增加明确的分支，不能让新阶段落入现有 Stage2 分支。
    """
    stage = stage_name(configs.train_stage)
    if stage == "Stage1":
        from .Stage1.Model import Model as StageModel
    else:
        from .Stage2.Model import Model as StageModel
    return StageModel


def Model(configs):
    """保留直接构造实例的便捷入口；Instrument 使用的是 resolve_model。"""
    return resolve_model(configs)(configs)
