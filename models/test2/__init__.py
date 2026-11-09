"""多阶段训练示例的公共入口。

导出当前阶段配置、训练类路由和实例工厂；来源工程仍由具体阶段通过
Model_Loader 加载，避免一级索引承担多阶段依赖管理。
"""

from .Config import Test2_Config
from .Model import Model, resolve_model

__all__ = ["Model", "Test2_Config", "resolve_model"]
