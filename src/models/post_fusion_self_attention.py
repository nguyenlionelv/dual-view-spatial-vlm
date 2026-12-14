"""Residual self-attention over fused visual tokens within each frame"""

import torch
from torch import nn


class PostFusionSelfAttention(nn.Module):
    def __init__(self, visual_dim, heads, alpha_init):
        super().__init__()
        self.norm = nn.LayerNorm(visual_dim)
        self.attention = nn.MultiheadAttention(visual_dim, heads, batch_first=True)
        self.alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))

    def forward(self, visual):
        """Update [batch, frames, patches, channels], preserving patch order."""
        patches = visual.flatten(0, 1)
        normalized = self.norm(patches)
        update, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        return (patches + self.alpha.to(update.dtype) * update).reshape_as(visual)
