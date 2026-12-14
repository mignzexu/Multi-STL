"""Retain the native rectangular grid in diffusers PatchEmbed."""

import torch
from diffusers.models.embeddings import PatchEmbed, get_2d_sincos_pos_embed


class RectangularPatchEmbed(PatchEmbed):
    def __init__(self, *, height, width, patch_size, in_channels, embed_dim, interpolation_scale):
        super().__init__(height=height, width=width, patch_size=patch_size,
                         in_channels=in_channels, embed_dim=embed_dim, interpolation_scale=interpolation_scale)
        grid = (height // patch_size, width // patch_size)
        position = get_2d_sincos_pos_embed(
            embed_dim, grid, base_size=grid[0], interpolation_scale=interpolation_scale,
        )
        self.pos_embed = torch.as_tensor(position, dtype=torch.float32).unsqueeze(0)
