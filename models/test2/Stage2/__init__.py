"""导出 Stage2 训练框架和组合网络；外部依赖由调用方显式提供。"""

from .Model import Model
from .Stage2_model import Stage2Net

__all__ = ["Model", "Stage2Net"]
