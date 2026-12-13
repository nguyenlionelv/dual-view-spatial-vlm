"""Camera-guided fusion of InternViT tokens and VGGT geometry."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class CGMF(nn.Module):
    def __init__(self, visual_dim, spatial_dim, head_dim, dropout):
        super().__init__()
        self.head_dim = head_dim
        self.visual_norm = nn.LayerNorm(visual_dim)
        self.spatial_norm = nn.LayerNorm(spatial_dim)
        self.query = nn.Linear(visual_dim, visual_dim)
        self.key = nn.Linear(spatial_dim, visual_dim)
        self.value = nn.Linear(spatial_dim, visual_dim)
        self.camera = nn.Linear(spatial_dim, visual_dim)
        self.geometry = nn.Sequential(
            nn.Linear(spatial_dim + visual_dim, visual_dim),
            nn.GELU(),
            nn.Linear(visual_dim, visual_dim),
            nn.LayerNorm(visual_dim),
        )
        self.spatial_qkv = nn.Linear(spatial_dim, 3 * visual_dim)
        self.spatial_residual = nn.Linear(spatial_dim, visual_dim)
        self.spatial_scale = nn.Parameter(torch.full((visual_dim,), 1e-5))
        self.spatial_weight = nn.Sequential(
            nn.Linear(visual_dim, visual_dim // 4),
            nn.ReLU(),
            nn.Linear(visual_dim // 4, 1),
            nn.Sigmoid(),
        )
        self.current_frame = nn.Parameter(torch.zeros(visual_dim))
        self.output = nn.Sequential(nn.Linear(visual_dim, visual_dim), nn.LayerNorm(visual_dim))
        self.output_value = nn.Linear(visual_dim, visual_dim)
        self.output_gate = nn.Linear(visual_dim, visual_dim)
        self.dropout = nn.Dropout(dropout)

    def attend(self, query, key, value):
        batch, frames, tokens, channels = query.shape
        heads = [
            tensor.flatten(0, 1).unflatten(-1, (-1, self.head_dim)).transpose(1, 2)
            for tensor in (query, key, value)
        ]
        output = F.scaled_dot_product_attention(*heads)
        return output.transpose(1, 2).reshape(batch, frames, tokens, channels)

    def camera_memory(self, camera):
        _, frames, _, channels = camera.shape
        device = camera.device
        positions = torch.arange(frames, device=device, dtype=torch.float32)
        frequencies = torch.arange(0, channels, 2, device=device, dtype=torch.float32)
        angles = positions[:, None] * torch.exp(frequencies * (-math.log(10000.0) / channels))
        positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1).to(camera.dtype)
        cameras = camera.squeeze(2) + positions
        diagonal = torch.eye(frames, device=device, dtype=camera.dtype)[None, :, :, None]
        return cameras[:, None] + diagonal * self.current_frame.to(camera.dtype)

    def forward(self, visual, spatial, camera):
        """Fuse [B,T,Lv,Dv] with [B,T,Ls,Ds] and [B,T,1,Ds]."""
        spatial = self.spatial_norm(spatial)
        query = self.query(self.visual_norm(visual))
        camera = self.camera(camera)
        geometry = self.geometry(torch.cat((spatial, camera.expand(-1, -1, spatial.size(2), -1)), dim=-1))
        key = self.key(spatial)
        value = self.value(spatial)
        key = key + geometry.to(key.dtype)
        value = value + geometry.to(value.dtype)

        context = self.attend(*self.spatial_qkv(spatial).chunk(3, dim=-1))
        spatial_features = self.spatial_residual(spatial) + context * self.spatial_scale.to(context.dtype)
        value = value * self.spatial_weight(spatial_features)

        cameras = self.camera_memory(camera)
        key = torch.cat((cameras, key), dim=2)
        value = torch.cat((cameras, value), dim=2)
        fused = self.output(self.attend(query, key, value))
        fused = self.output_value(fused) * F.silu(self.output_gate(camera))
        return self.dropout(visual.to(fused.dtype) + fused)
