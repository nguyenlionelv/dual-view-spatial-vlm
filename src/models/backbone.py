"""Load InternVL3-2B and compute its answer-token training loss."""

import os

import torch
from torch.nn import functional as F

from src.data.internvl_inputs import InternVLInputs
from src.data.video import load_clip


class InternVLBackbone:
    checkpoint_fields = ("model_id", "model_revision")

    def __init__(self, model, tokenizer, device, gradient_checkpointing):
        self.model = model
        self.device = device
        self.fp16 = device.type == "cuda"
        self.gradient_checkpointing = gradient_checkpointing
        self.image_size = model.config.force_image_size or model.config.vision_config.image_size
        self.inputs = InternVLInputs(model, tokenizer)

        model.requires_grad_(False)
        model.language_model.config.use_cache = False
        if gradient_checkpointing:
            model.language_model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )

    def set_training(self, training):
        self.model.eval()
        self.trainable_module.train(training)
        # Transformers recomputes decoder layers only in training mode.
        self.model.language_model.train(training and self.gradient_checkpointing)

    def load_video(self, path, frames):
        return load_clip(path, frames, self.image_size)

    def load_training_video(self, path, frames):
        return self.load_video(path, frames)

    def extract_feature(self, pixels):
        pixels = pixels.to(self.device, dtype=self.model.vision_model.dtype)
        return self.model.extract_feature(pixels)

    def generation_inputs(self, video, features, question, frames):
        self.model.img_context_token_id = self.inputs.context_id
        tokenizer = self.inputs.tokenizer
        prompt = self.inputs.build_prompt({"question": question}, frames)
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(self.device)
        pixels = video[0] if isinstance(video, tuple) else video
        return dict(inputs, pixel_values=pixels, visual_features=features,
                    eos_token_id=self.inputs.stop_id, pad_token_id=tokenizer.pad_token_id)

    def decode_generation(self, tokens, input_ids):
        answer = self.inputs.tokenizer.decode(tokens[0], skip_special_tokens=True)
        return answer.split(self.model.conv_template.sep.strip())[0].strip()

    def loss_sum(self, video, input_ids, labels):
        input_ids = input_ids.to(self.device)
        labels = labels.to(self.device)
        image_positions = input_ids.eq(self.inputs.context_id).nonzero(as_tuple=True)[0]
        llm = self.model.language_model
        with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.fp16):
            visual = self.extract_feature(video).flatten(0, 1)
            embeddings = llm.get_input_embeddings()(input_ids)
            embeddings = embeddings.index_copy(0, image_positions, visual.to(embeddings.dtype))
            # Each target uses the logits from the previous position. Materialize only those logits.
            positions = labels[1:].ne(-100).nonzero(as_tuple=True)[0]
            logits = llm(
                inputs_embeds=embeddings.unsqueeze(0),
                logits_to_keep=positions,
                use_cache=False,
                return_dict=True,
            ).logits[0]
        return F.cross_entropy(logits.float(), labels[positions + 1], reduction="sum")


class InternVLProjector(InternVLBackbone):
    checkpoint_key = "projector"

    def __init__(self, model, tokenizer, device, gradient_checkpointing):
        super().__init__(model, tokenizer, device, gradient_checkpointing)
        self.projector = model.mlp1.float().requires_grad_(True)
        self.trainable_module = self.projector
        self.set_training(False)


def load_internvl(settings, device):
    os.environ.setdefault("USE_TF", "0")
    from transformers import AutoModel, AutoTokenizer

    model_id = settings["model_id"]
    options = {"revision": settings["model_revision"], "trust_remote_code": True}
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=False, **options)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    model = AutoModel.from_pretrained(
        model_id, torch_dtype=dtype, use_flash_attn=False, **options
    ).to(device)
    # In the pinned Transformers version Qwen2 selects the attention backend at forward time.
    model.language_model.config._attn_implementation = "sdpa"
    return model, tokenizer


def load_model(settings, device):
    model, tokenizer = load_internvl(settings, device)
    return InternVLProjector(model, tokenizer, device, settings["gradient_checkpointing"])
