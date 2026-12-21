"""Compatibility re-exports for TianXing-S2S Stage1 (CodecStage) and Stage2 (DiffusionStage)."""

from .Stage1.Model import CodecStage
from .Stage2.Model import DiffusionStage

__all__ = ["CodecStage", "DiffusionStage"]
