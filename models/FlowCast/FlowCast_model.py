"""Compatibility imports for the original combined FlowCast network module."""

from .Stage1.Stage1_model import FrameCodec, PatchDiscriminator
from .Stage2.Stage2_model import LatentFlow, VelocityField

__all__ = ["FrameCodec", "PatchDiscriminator", "LatentFlow", "VelocityField"]
