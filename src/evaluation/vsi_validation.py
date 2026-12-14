"""Paired generation on the scene-held-out split of VSI-Train-10k."""

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch


NUMERIC_TASKS = {"object_count", "absolute_distance", "object_size", "room_size"}
CHOICES = {"A", "B", "C", "D"}
RELATIVE_ERROR_LIMITS = 1 - np.linspace(0.5, 0.95, 10)


def score_answer(task, answer, target):
    token = answer.strip().split(" ", 1)[0].rstrip(".").upper()
    if task in NUMERIC_TASKS:
        try:
            prediction = float(token)
        except ValueError:
            return "MRA", 0.0, True
        if not math.isfinite(prediction):
            return "MRA", 0.0, True
        expected = float(target)
        error = abs(prediction - expected)
        score = float((error <= abs(expected) * RELATIVE_ERROR_LIMITS).mean())
        return "MRA", score, False
    return "Accuracy", float(token == target.strip().upper()), token not in CHOICES


@torch.inference_mode()
def compare_projector_cgmf(model, rows, settings, generation):
    model.set_training(False)
    model.place_encoders(model.device)
    internvl = model.model
    tokenizer = model.inputs.tokenizer
    internvl.img_context_token_id = model.inputs.context_id
    rows_by_video = defaultdict(list)
    for row in rows:
        rows_by_video[row["video"]].append(row)

    results = []
    for video_path, questions in rows_by_video.items():
        video = model.load_video(Path(settings["video_root"]) / video_path, settings["frames"])
        pixels = video[0].to(model.device, dtype=internvl.vision_model.dtype)
        with torch.autocast(model.device.type, dtype=torch.float16, enabled=model.fp16):
            visual_features = {
                "projector": internvl.extract_feature(pixels),
                "projector_cgmf": model.extract_feature(video),
            }
        for row in questions:
            prompt = model.inputs.build_prompt(row, settings["frames"])
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
            for variant, features in visual_features.items():
                tokens = internvl.generate(
                    **inputs,
                    pixel_values=pixels,
                    visual_features=features,
                    eos_token_id=model.inputs.stop_id,
                    pad_token_id=tokenizer.pad_token_id,
                    **generation,
                )
                answer = tokenizer.decode(tokens[0], skip_special_tokens=True)
                answer = answer.split(internvl.conv_template.sep.strip())[0].strip()
                metric, score, parse_error = score_answer(row["task"], answer, row["answer"])
                results.append({
                    "id": row["id"],
                    "scene": row["scene"],
                    "task": row["task"],
                    "metric": metric,
                    "model": variant,
                    "answer": answer,
                    "ground_truth": row["answer"],
                    "score": score,
                    "parse_error": parse_error,
                })
    return results
