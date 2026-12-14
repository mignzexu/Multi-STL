"""Normalization API used by newer diffusers networks."""

from inspect import signature

import torch
from torch import nn
from diffusers.models.normalization import RMSNorm as DiffusersRMSNorm

if "bias" in signature(DiffusersRMSNorm).parameters:
    RMSNorm = DiffusersRMSNorm
else:

    class RMSNorm(DiffusersRMSNorm):
        def __init__(self, dim, eps, elementwise_affine=True, bias=False):
            super().__init__(dim, eps, elementwise_affine)
            self.bias = nn.Parameter(torch.zeros(dim)) if bias else None

        def forward(self, hidden_states):
            output = super().forward(hidden_states)
            return output if self.bias is None else output + self.bias
