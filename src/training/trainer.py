"""Train and validate the selected model adaptation module."""

import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch

from src.training.checkpoint import TrainingCheckpoints


@dataclass(frozen=True)
class TrainingExample:
    video: str
    input_ids: torch.Tensor
    labels: torch.Tensor
    target_tokens: int


def loss_for_example(model, example, settings):
    video_path = Path(settings["video_root"]) / example.video
    video = model.load_training_video(video_path, settings["frames"])
    return model.loss_sum(video, example.input_ids, example.labels)


@torch.no_grad()
def validate(model, examples, settings):
    model.set_training(False)
    loss = sum(loss_for_example(model, example, settings).item() for example in examples)
    return loss / sum(example.target_tokens for example in examples)


def run_training(model, splits, settings, output, max_steps=None, resume=False):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if resume:
        with (output / "splits.json").open(encoding="utf-8") as saved_splits:
            splits = json.load(saved_splits)

    examples = {}
    for split, rows in splits.items():
        encoded = []
        for row in rows:
            input_ids, labels = model.inputs.encode_qa(row, settings["frames"])
            encoded.append(TrainingExample(row["video"], input_ids, labels, labels.ne(-100).sum().item()))
        examples[split] = encoded
        print(f"{split}: {len(rows)} QA, {len({row['scene'] for row in rows})} scenes, "
              f"tasks={dict(Counter(row['task'] for row in rows))}", flush=True)

    trainable = list(model.trainable_module.parameters())
    print(f"Trainable {model.checkpoint_key} parameters: {sum(p.numel() for p in trainable):,}", flush=True)
    optimizer = torch.optim.AdamW(
        trainable, lr=settings["learning_rate"], weight_decay=settings["weight_decay"]
    )
    scaler = torch.amp.GradScaler("cuda", enabled=model.fp16, init_scale=1024)
    checkpoints = TrainingCheckpoints(output, model, optimizer, scaler, settings)
    state = checkpoints.start(splits, resume)

    def record(metrics):
        print(json.dumps(metrics), flush=True)
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as file:
            file.write(json.dumps(metrics) + "\n")

    train = examples["train"]
    validate_every = settings.get("validate_every", 0)

    def validate_checkpoint():
        if not state["pending_validation"]:
            state["pending_validation"] = True
            checkpoints.save_progress(state)
        started = time.perf_counter()
        val_loss = validate(model, examples["val"], settings)
        is_best = state["updates"] > 0 and val_loss < state["best_val_loss"]
        record(dict(step=state["step"], epoch=state["epoch"] + 1, val_loss=val_loss,
                    best_checkpoint=is_best, validation_seconds=round(time.perf_counter() - started, 3)))
        if is_best:
            checkpoints.export_weights(state["step"], val_loss)
            state["best_val_loss"] = val_loss
        if state["offset"] == len(train):
            state.update(epoch=state["epoch"] + 1, offset=0)
        state["pending_validation"] = False
        checkpoints.save_progress(state)

    if state["pending_validation"]:
        validate_checkpoint()
    while state["epoch"] < settings["epochs"] and (max_steps is None or state["step"] < max_steps):
        epoch = state["epoch"]
        order = list(range(len(train)))
        random.Random(settings["seed"] + epoch).shuffle(order)
        model.set_training(True)
        for start in range(state["offset"], len(order), settings["grad_accum"]):
            indices = order[start : start + settings["grad_accum"]]
            group = [train[index] for index in indices]
            supervised = sum(example.target_tokens for example in group)
            optimizer.zero_grad(set_to_none=True)
            if model.fp16:
                torch.cuda.reset_peak_memory_stats(model.device)
            started = time.perf_counter()
            loss_total = torch.zeros((), device=model.device)
            for example in group:
                loss = loss_for_example(model, example, settings)
                scaler.scale(loss / supervised).backward()
                loss_total += loss.detach()
            loss_value = loss_total.item() / supervised
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(
                trainable, 1.0, error_if_nonfinite=not model.fp16
            ).item()
            step_applied = math.isfinite(grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if model.fp16:
                torch.cuda.synchronize(model.device)

            state["offset"] = start + len(group)
            state["step"] += 1
            state["updates"] += int(step_applied)
            metrics = dict(step=state["step"], epoch=epoch + 1, train_loss=loss_value,
                           grad_norm=grad_norm if step_applied else None,
                           optimizer_update=step_applied, seconds=round(time.perf_counter() - started, 3))
            if model.fp16:
                metrics["peak_vram_mib"] = round(torch.cuda.max_memory_allocated(model.device) / 2**20)
            record(metrics)
            reached_limit = max_steps is not None and state["step"] >= max_steps
            if reached_limit or state["offset"] == len(order):
                break
            if validate_every > 0 and state["step"] % validate_every == 0:
                validate_checkpoint()
                model.set_training(True)
            elif state["step"] % settings["save_every"] == 0:
                checkpoints.save_progress(state)
        validate_checkpoint()
    return state
