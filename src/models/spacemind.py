"""InternVL and VGGT with CGMF before InternVL's visual projector."""

import torch

from src.data.video import internvl_pixels, read_frames, vggt_pixels
from src.models.backbone import InternVLBackbone, load_internvl
from src.models.cgmf import CGMF
from src.models.vggt_encoder import load_vggt_encoder


class SpaceMind(InternVLBackbone):
    checkpoint_key = "cgmf"
    checkpoint_fields = InternVLBackbone.checkpoint_fields + (
        "frames", "vggt_model_id", "vggt_revision", "vggt_image_size", "cgmf_head_dim", "cgmf_dropout",
    )

    def __init__(self, model, tokenizer, spatial_encoder, device, settings):
        super().__init__(model, tokenizer, device, settings["gradient_checkpointing"])
        self.spatial_encoder = spatial_encoder
        self.spatial_image_size = settings["vggt_image_size"]
        self.fusion = CGMF(
            model.config.vision_config.hidden_size,
            spatial_encoder.output_dim,
            settings["cgmf_head_dim"],
            settings["cgmf_dropout"],
        ).to(device)
        self.trainable_module = self.fusion
        self.set_training(False)

    def load_video(self, path, frames):
        images = read_frames(path, frames)
        return (
            internvl_pixels(images, self.image_size),
            vggt_pixels(images, self.spatial_image_size, self.spatial_encoder.patch_size),
        )

    @torch.no_grad()
    def encode_video(self, pixels, geometry_pixels):
        vision = self.model.vision_model
        pixels = pixels.to(self.device, dtype=vision.dtype)
        layer = self.model.select_layer
        features = vision(pixel_values=pixels, output_hidden_states=layer != -1, return_dict=True)
        visual = features.last_hidden_state if layer == -1 else features.hidden_states[layer]
        geometry_pixels = geometry_pixels.unsqueeze(0).to(self.device, dtype=vision.dtype)
        spatial, camera = self.spatial_encoder(geometry_pixels)
        return visual[None, :, 1:], spatial, camera

    def extract_feature(self, video):
        pixels, geometry_pixels = video
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            visual, spatial, camera = self.encode_video(pixels, geometry_pixels)
            fused = self.fusion(visual, spatial, camera)
            height, width = (size // self.model.patch_size for size in pixels.shape[-2:])
            grid = fused.squeeze(0).unflatten(1, (height, width))
            grid = self.model.pixel_shuffle(grid, scale_factor=self.model.downsample_ratio)
            return self.model.mlp1(grid.flatten(1, 2))


class ProjectorCGMF(SpaceMind):
    checkpoint_key = "projector_cgmf"
    checkpoint_fields = SpaceMind.checkpoint_fields + ("projector_sha256",)


def load_spacemind(settings, device, projector_weights=None):
    model, tokenizer = load_internvl(settings, device)
    spatial_encoder = load_vggt_encoder(settings, device, model.vision_model.dtype)
    if projector_weights is None:
        return SpaceMind(model, tokenizer, spatial_encoder, device, settings)
    model.mlp1.load_state_dict(projector_weights)
    return ProjectorCGMF(model, tokenizer, spatial_encoder, device, settings)
