"""InternVL and VGGT with CGMF before InternVL's visual projector."""

from collections import Counter
from pathlib import Path

import torch
from tqdm.auto import tqdm

from src.data.feature_cache import VideoFeatureCache, VideoFeatures
from src.data.video import internvl_pixels, read_frames, sample_clip, vggt_pixels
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
        self.encoder_device = device
        self.feature_cache = None
        if settings.get("feature_cache_dir"):
            signature = {
                "format": 1,
                "model_id": settings["model_id"],
                "model_revision": settings["model_revision"],
                "vision_layer": model.select_layer,
                "vision_size": self.image_size,
                "vision_patch": model.patch_size,
                "vggt_model_id": settings["vggt_model_id"],
                "vggt_revision": settings["vggt_revision"],
                "vggt_size": self.spatial_image_size,
                "vggt_patch": spatial_encoder.patch_size,
                "dataset_revision": settings["dataset_revision"],
                "resolution_policy": "internvl_bicubic_vggt_white_pad",
                "frame_sampling": "segment_midpoints",
                "encoder_dtype": str(model.vision_model.dtype),
                "autocast_fp16": self.fp16,
                "torch_version": str(torch.__version__),
                "device_type": device.type,
            }
            self.feature_cache = VideoFeatureCache(
                settings["feature_cache_dir"],
                signature,
                settings["feature_cache_gib"],
                settings["feature_cache_reserve_gib"],
            )
        self.fusion = CGMF(
            model.config.vision_config.hidden_size,
            spatial_encoder.output_dim,
            settings["cgmf_head_dim"],
            settings["cgmf_dropout"],
        ).to(device)
        self.trainable_module = self.fusion
        self.set_training(False)

    def load_video(self, path, frames):
        return self.preprocess(read_frames(path, frames))

    def preprocess(self, images):
        return (
            internvl_pixels(images, self.image_size),
            vggt_pixels(images, self.spatial_image_size, self.spatial_encoder.patch_size),
        )

    def place_encoders(self, device):
        if self.encoder_device != device:
            self.model.vision_model.to(device)
            self.spatial_encoder.to(device)
            self.encoder_device = device

    def cache_video(self, path, frames, cache_path, metadata):
        images, frame_ids = sample_clip(path, frames)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            features = VideoFeatures(*self.encode_video(*self.preprocess(images)))
        self.feature_cache.write(cache_path, metadata, frame_ids, features)
        return features

    def load_training_video(self, path, frames):
        if self.feature_cache is None:
            return self.load_video(path, frames)
        cache_path, metadata = self.feature_cache.key(path, frames)
        cached = self.feature_cache.read(cache_path)
        if cached is not None:
            return cached
        return self.cache_video(path, frames, cache_path, metadata)

    def prepare_feature_cache(self, splits, settings, precompute=True):
        if self.feature_cache is None or not precompute:
            return
        root = Path(settings["video_root"])
        frames = settings["frames"]
        counts = Counter(root / row["video"] for rows in splits.values() for row in rows)
        videos = sorted(counts, key=lambda path: (-counts[path], path.as_posix()))
        entries = [(path, *self.feature_cache.key(path, frames)) for path in videos]
        missing = [(path, cache_path, metadata) for path, cache_path, metadata in entries if not cache_path.is_file()]
        for path, cache_path, metadata in tqdm(missing, desc="Cache InternViT/VGGT", unit="video"):
            if not self.feature_cache.can_store(self.feature_cache.last_entry_size):
                break
            self.cache_video(path, frames, cache_path, metadata)
            if not cache_path.is_file():
                break
        ready = sum(cache_path.is_file() for _, cache_path, _ in entries)
        print(f"Cache InternViT/VGGT: {ready}/{len(entries)} video", flush=True)
        if ready == len(entries):
            self.place_encoders(torch.device("cpu"))

    def feature_cache_summary(self):
        if self.feature_cache is not None:
            return self.feature_cache.summary()
        return None

    @torch.no_grad()
    def encode_video(self, pixels, geometry_pixels):
        self.place_encoders(self.device)
        vision = self.model.vision_model
        pixels = pixels.to(self.device, dtype=vision.dtype)
        layer = self.model.select_layer
        features = vision(pixel_values=pixels, output_hidden_states=layer != -1, return_dict=True)
        visual = features.last_hidden_state if layer == -1 else features.hidden_states[layer]
        geometry_pixels = geometry_pixels.unsqueeze(0).to(self.device, dtype=vision.dtype)
        spatial, camera = self.spatial_encoder(geometry_pixels)
        return visual[None, :, 1:], spatial, camera

    def extract_feature(self, video):
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            if isinstance(video, VideoFeatures):
                features = video.to(self.device)
            else:
                features = VideoFeatures(*self.encode_video(*video))
            fused = self.fusion(features.visual, features.spatial, features.camera)
            grid_size = self.image_size // self.model.patch_size
            grid = fused.squeeze(0).unflatten(1, (grid_size, grid_size))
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
