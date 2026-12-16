"""Qwen2.5-VL with optional per-frame CGMF before its pretrained patch merger."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from src.data.qwen_vl_inputs import QwenVLInputs
from src.data.video import read_frames, vggt_pixels
from src.models.cgmf import CGMF
from src.models.post_fusion_self_attention import PostFusionSelfAttention
from src.models.vggt_encoder import load_vggt_encoder


class QwenWithImageFeatures(Qwen2_5_VLForConditionalGeneration):
    """Reuse one set of image embeddings across questions on the same scene."""

    def embed_images(self, ids, features):
        embeddings = self.get_input_embeddings()(ids)
        mask = ids.eq(self.config.image_token_id).unsqueeze(-1)
        return embeddings.masked_scatter(mask, features.to(embeddings.dtype))

    def prepare_inputs_for_generation(self, input_ids, visual_features=None, **kwargs):
        inputs = super().prepare_inputs_for_generation(input_ids, **kwargs)
        if visual_features is not None and inputs["cache_position"][0] == 0:
            # Keep input_ids and image_grid_thw for Qwen's native multimodal RoPE.
            inputs["inputs_embeds"] = self.embed_images(inputs["input_ids"], visual_features)
        return inputs


class QwenVLBackbone:
    checkpoint_fields = ("model_id", "model_revision", "frames", "min_pixels", "max_pixels")

    def __init__(self, model, processor, device):
        self.model = model.requires_grad_(False).eval()
        self.inputs = QwenVLInputs(processor, model.config.image_token_id)
        self.device = device
        self.fp16 = device.type == "cuda"

    def set_training(self, training):
        self.model.eval()

    def load_video(self, path, frames):
        return self.preprocess(read_frames(path, frames))

    def preprocess(self, images):
        data = self.inputs.processor.image_processor(images=images, return_tensors="pt")
        return data.pixel_values.to(self.device, self.model.visual.dtype), data.image_grid_thw.to(self.device)

    def extract_feature(self, video):
        pixels, grid = video
        return self.model.visual(pixels, grid_thw=grid)

    def generation_inputs(self, video, features, question, frames):
        grid = video[1]
        ids = self.inputs.prompt_ids(question, frames).to(self.device)
        ids = ids.repeat_interleave(self.inputs.token_repeats(ids, grid)).unsqueeze(0)
        return dict(
            input_ids=ids, attention_mask=torch.ones_like(ids), image_grid_thw=grid,
            visual_features=features, use_cache=True,
        )

    def decode_generation(self, tokens, input_ids):
        return self.inputs.tokenizer.decode(tokens[0, input_ids.size(1):], skip_special_tokens=True).strip()


class TrainableQwenVL(QwenVLBackbone):
    """Share answer-token supervision and training modes across Qwen variants."""

    decoder_training_mode = False

    def __init__(self, model, processor, device, settings):
        super().__init__(model, processor, device)
        self.gradient_checkpointing = settings["gradient_checkpointing"]
        if self.gradient_checkpointing:
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    def set_training(self, training):
        self.model.eval()
        self.model.model.train(training and (self.gradient_checkpointing or self.decoder_training_mode))
        self.trainable_module.train(training)

    def load_training_video(self, path, frames):
        return self.load_video(path, frames)

    def loss_sum(self, video, input_ids, labels):
        grid = video[1]
        ids = input_ids.to(self.device)
        repeats = self.inputs.token_repeats(ids, grid)
        ids = ids.repeat_interleave(repeats).unsqueeze(0)
        labels = labels.to(self.device).repeat_interleave(repeats)
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            embeddings = self.model.embed_images(ids, self.extract_feature(video))
            positions, _ = self.model.get_rope_index(ids, image_grid_thw=grid)
            hidden = self.model.model(
                inputs_embeds=embeddings, position_ids=positions, use_cache=False, return_dict=True,
            ).last_hidden_state
            supervised = labels[1:].ne(-100)
            logits = self.model.lm_head(hidden[0, :-1][supervised])
        return F.cross_entropy(logits.float(), labels[1:][supervised], reduction="sum")


class QwenVLProjector(TrainableQwenVL):
    checkpoint_key = "qwen_projector"
    checkpoint_fields = TrainableQwenVL.checkpoint_fields + ("model_variant",)

    def __init__(self, model, processor, device, settings):
        super().__init__(model, processor, device, settings)
        # Keep trainable weights in FP32 for autocast and GradScaler.
        self.trainable_module = model.visual.merger.float().requires_grad_(True)
        if settings["model_variant"] == "qwen_vl_projector_warmstart":
            self.checkpoint_fields += ("projector_sha256",)
        self.set_training(False)


LORA_CHECKPOINT_FIELDS = ("lora_rank", "lora_alpha", "lora_dropout", "lora_target_modules")


def attach_decoder_lora(model, settings):
    from peft import LoraConfig, inject_adapter_in_model

    targets = settings["lora_target_modules"]
    lora_config = LoraConfig(
        r=settings["lora_rank"], lora_alpha=settings["lora_alpha"],
        lora_dropout=settings["lora_dropout"], target_modules=targets, bias="none",
    )
    decoder = inject_adapter_in_model(lora_config, model.model)
    adapters = torch.nn.ModuleDict()
    for i, layer in enumerate(decoder.layers):
        for name in targets:
            projection = getattr(layer.self_attn, name)
            adapters[f"layer_{i}_{name}"] = torch.nn.ModuleDict({
                "lora_A": projection.lora_A["default"], "lora_B": projection.lora_B["default"],
            })
    # Register the same adapter modules for the optimizer and checkpoint export.
    return adapters.float()


class QwenVLLoRA(TrainableQwenVL):
    checkpoint_key = "qwen_lora"
    checkpoint_fields = TrainableQwenVL.checkpoint_fields + ("model_variant",) + LORA_CHECKPOINT_FIELDS
    decoder_training_mode = True

    def __init__(self, model, processor, device, settings):
        super().__init__(model, processor, device, settings)
        self.trainable_module = attach_decoder_lora(model, settings)
        self.set_training(False)


class QwenVLCGMF(TrainableQwenVL):
    checkpoint_key = "qwen_cgmf"
    checkpoint_fields = QwenVLBackbone.checkpoint_fields + (
        "vggt_model_id", "vggt_revision", "vggt_image_size", "cgmf_head_dim", "cgmf_dropout",
    )

    def __init__(self, model, processor, spatial_encoder, device, settings):
        super().__init__(model, processor, device, settings)
        self.spatial_encoder = spatial_encoder
        self.spatial_image_size = settings["vggt_image_size"]
        visual_dim = model.config.vision_config.hidden_size
        self.fusion = CGMF(
            visual_dim, spatial_encoder.output_dim,
            settings["cgmf_head_dim"], settings["cgmf_dropout"],
        ).to(device)
        self.post_fusion = torch.nn.Identity()
        self.trainable_module = self.fusion
        variant = settings["model_variant"]
        if variant in (
            "qwen_vl_cgmf_projector",
            "qwen_vl_cgmf_projector_self_attention",
            "qwen_vl_cgmf_warmstart_projector",
            "qwen_vl_cgmf_self_attention_warmstart_projector",
        ):
            # The trainer uses autocast and GradScaler with FP32 trainable weights
            projector = model.visual.merger.float().requires_grad_(True)
            self.trainable_module = torch.nn.ModuleDict({"cgmf": self.fusion, "projector": projector})
            self.checkpoint_key = f"qwen_{variant.removeprefix('qwen_vl_')}"
            self.checkpoint_fields += ("model_variant",)
            if variant in ("qwen_vl_cgmf_warmstart_projector", "qwen_vl_cgmf_self_attention_warmstart_projector"):
                self.checkpoint_fields += ("projector_sha256",)
            if variant in ("qwen_vl_cgmf_projector_self_attention", "qwen_vl_cgmf_self_attention_warmstart_projector"):
                self.post_fusion = PostFusionSelfAttention(
                    visual_dim, settings["post_fusion_attention_heads"], settings["post_fusion_alpha_init"],
                ).to(device)
                self.trainable_module["post_fusion"] = self.post_fusion
                self.checkpoint_fields += ("post_fusion_attention_heads", "post_fusion_alpha_init")
        self.set_training(False)

    def preprocess(self, images):
        pixels, grid = super().preprocess(images)
        geometry = vggt_pixels(images, self.spatial_image_size, self.spatial_encoder.patch_size)
        return pixels, grid, geometry

    def extract_feature(self, video):
        pixels, grid, geometry = video
        with torch.no_grad():
            spatial, camera = self.spatial_encoder(geometry.unsqueeze(0).to(pixels))

        def fuse_before_merger(module, args):
            # Qwen groups windows within each image, preserving frame boundaries.
            # CGMF keeps query order. Qwen then merges and restores spatial order.
            patches = args[0].reshape(1, grid.size(0), -1, args[0].size(-1))
            fused = self.fusion(patches, spatial, camera)
            return (self.post_fusion(fused).reshape_as(args[0]),)

        with self.model.visual.merger.register_forward_pre_hook(fuse_before_merger):
            return self.model.visual(pixels, grid_thw=grid)


class QwenVLFrozenProjectorCGMF(QwenVLCGMF):
    checkpoint_key = "qwen_cgmf_frozen_projector"
    checkpoint_fields = QwenVLCGMF.checkpoint_fields + ("model_variant", "projector_sha256")


class QwenVLCGMFLoRA(QwenVLCGMF):
    checkpoint_key = "qwen_cgmf_warmstart_projector_lora"
    checkpoint_fields = QwenVLCGMF.checkpoint_fields + ("model_variant", "cgmf_source_sha256") + LORA_CHECKPOINT_FIELDS
    decoder_training_mode = True

    def __init__(self, model, processor, spatial_encoder, device, settings, fusion_weights):
        super().__init__(model, processor, spatial_encoder, device, settings)
        vision_modules = torch.nn.ModuleDict({"cgmf": self.fusion, "projector": model.visual.merger.float()})
        vision_modules.load_state_dict(fusion_weights)
        vision_modules.requires_grad_(False).eval()
        self.trainable_module = attach_decoder_lora(model, settings)
        self.set_training(False)


def load_checkpoint_with_hash(path):
    with Path(path).open("rb") as file:
        sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        file.seek(0)
        return torch.load(file, map_location="cpu", weights_only=True), sha256


def load_qwen_vl(settings, device):
    variant = settings["model_variant"]
    use_projector_checkpoint = variant in (
        "qwen_vl_projector_warmstart",
        "qwen_vl_cgmf_frozen_projector",
        "qwen_vl_cgmf_warmstart_projector",
        "qwen_vl_cgmf_self_attention_warmstart_projector",
    )
    if use_projector_checkpoint:
        projector_checkpoint, settings["projector_sha256"] = load_checkpoint_with_hash(settings["projector_checkpoint"])
        settings.update({name: projector_checkpoint[name] for name in QwenVLBackbone.checkpoint_fields})
    elif variant == "qwen_vl_cgmf_warmstart_projector_lora":
        cgmf_checkpoint, settings["cgmf_source_sha256"] = load_checkpoint_with_hash(settings["cgmf_checkpoint"])
        settings.update({name: cgmf_checkpoint[name] for name in QwenVLCGMF.checkpoint_fields})

    model_id = settings["model_id"]
    revision = settings["model_revision"]
    processor = AutoProcessor.from_pretrained(
        model_id, revision=revision, min_pixels=settings["min_pixels"], max_pixels=settings["max_pixels"],
        use_fast=False,
    )
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = QwenWithImageFeatures.from_pretrained(
        model_id, revision=revision, torch_dtype=dtype, attn_implementation="sdpa",
    ).to(device)
    if use_projector_checkpoint:
        model.visual.merger.float().load_state_dict(projector_checkpoint[QwenVLProjector.checkpoint_key])
    if variant == "qwen_vl_pretrained":
        return QwenVLBackbone(model, processor, device)
    if variant == "qwen_vl_lora":
        return QwenVLLoRA(model, processor, device, settings)
    if variant in ("qwen_vl_projector", "qwen_vl_projector_warmstart"):
        return QwenVLProjector(model, processor, device, settings)
    spatial_encoder = load_vggt_encoder(settings, device, dtype)
    if variant == "qwen_vl_cgmf_frozen_projector":
        return QwenVLFrozenProjectorCGMF(model, processor, spatial_encoder, device, settings)
    if variant == "qwen_vl_cgmf_warmstart_projector_lora":
        return QwenVLCGMFLoRA(
            model, processor, spatial_encoder, device, settings, cgmf_checkpoint["qwen_cgmf_warmstart_projector"],
        )
    return QwenVLCGMF(model, processor, spatial_encoder, device, settings)
