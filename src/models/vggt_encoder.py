"""Load only VGGT's frozen aggregator and split its final latent tokens."""

import torch
from torch import nn


class VGGTEncoder(nn.Module):
    def __init__(self, aggregator):
        super().__init__()
        self.aggregator = aggregator
        self.patch_size = aggregator.patch_size
        self.output_dim = 2 * aggregator.camera_token.shape[-1]
        self.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, frames):
        layers, patch_start = self.aggregator(frames)
        tokens = layers[-1]
        return tokens[:, :, patch_start:], tokens[:, :, :1]


def load_vggt_encoder(settings, device, dtype):
    from accelerate import init_empty_weights
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from vggt.models.aggregator import Aggregator

    path = hf_hub_download(
        settings["vggt_model_id"], "model.safetensors", revision=settings["vggt_revision"]
    )
    with init_empty_weights():
        aggregator = Aggregator(cached_layer_indices=())
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        weights = {
            key.removeprefix("aggregator."): checkpoint.get_tensor(key)
            for key in checkpoint.keys()
            if key.startswith("aggregator.")
        }
        aggregator.load_state_dict(weights, assign=True)
    return VGGTEncoder(aggregator.to(device=device, dtype=dtype))
