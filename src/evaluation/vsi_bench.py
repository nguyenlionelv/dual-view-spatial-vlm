"""Evaluate a trained model on VSI-Bench with the official scorer."""

import hashlib
import json
import math
import random
import runpy
import shutil
from collections import defaultdict
from pathlib import Path
from time import perf_counter
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
import torch
from huggingface_hub import hf_hub_download
from tqdm.auto import tqdm


TASKS = (
    ("All tasks", "Overall", "Macro average", "overall"),
    ("Configurational", "Object Count", "MRA", "object_counting_MRA:.5:.95:.05"),
    ("Configurational", "Relative Distance", "Accuracy", "object_rel_distance_accuracy"),
    ("Configurational", "Relative Direction", "Accuracy", "object_rel_direction_accuracy"),
    ("Configurational", "Route Planning", "Accuracy", "route_planning_accuracy"),
    ("Measurement Estimation", "Object Size", "MRA", "object_size_estimation_MRA:.5:.95:.05"),
    ("Measurement Estimation", "Room Size", "MRA", "room_size_estimation_MRA:.5:.95:.05"),
    ("Measurement Estimation", "Absolute Distance", "MRA", "object_abs_distance_MRA:.5:.95:.05"),
    ("Spatiotemporal", "Appearance Order", "Accuracy", "obj_appearance_order_accuracy"),
)


def select_questions(annotations, limit, seed):
    by_type = defaultdict(list)
    for doc in sorted(annotations, key=lambda item: item["id"]):
        by_type[doc["question_type"]].append(doc)
    if limit is not None:
        rng = random.Random(seed)
        for questions in by_type.values():
            rng.shuffle(questions)
    selected = [doc for questions in by_type.values() for doc in questions[:limit]]
    return sorted(selected, key=lambda item: item["id"])


def prepare_videos(by_scene, settings):
    missing_by_source = defaultdict(list)
    for source, scene in sorted(by_scene):
        video = Path(settings["video_root"]) / source / f"{scene}.mp4"
        if not video.is_file():
            missing_by_source[source].append(video)

    for source, paths in missing_by_source.items():
        archive_name = f"{source}.zip"
        archive_path = (
            Path(settings["video_archives"]) / archive_name
            if settings["video_archives"] else hf_hub_download(
                settings["dataset_id"], archive_name, repo_type="dataset", revision=settings["dataset_revision"]
            )
        )
        with ZipFile(archive_path) as archive:
            members = {Path(member.filename).name: member for member in archive.infolist() if not member.is_dir()}
            for path in paths:
                path.parent.mkdir(parents=True, exist_ok=True)
                temporary = path.with_suffix(".mp4.part")
                with archive.open(members[path.name]) as video, temporary.open("wb") as output:
                    shutil.copyfileobj(video, output)
                temporary.replace(path)
        print(f"{source}: giải nén {len(paths)} video")


def load_evaluator(cache_dir, revision):
    directory = Path(cache_dir) / "evaluator" / revision
    directory.mkdir(parents=True, exist_ok=True)
    url = (
        "https://raw.githubusercontent.com/vision-x-nyu/thinking-in-space/"
        f"{revision}/lmms_eval/tasks/vsibench"
    )
    for name in ("utils.py", "vsibench.yaml"):
        target = directory / name
        if not target.is_file():
            with urlopen(f"{url}/{name}", timeout=45) as response:
                target.write_bytes(response.read())
    return runpy.run_path(str(directory / "utils.py"))


def score_prediction(evaluator, doc, answer):
    scored = evaluator["vsibench_process_results"](doc.copy(), [answer])["vsibench_score"]
    token = evaluator["fuzzy_matching"](answer)
    if doc["question_type"] in evaluator["NA_QUESTION_TYPES"]:
        metric = "MRA:.5:.95:.05"
        parsed = evaluator["to_float"](token)
        valid = parsed is not None and math.isfinite(parsed)
    else:
        metric = "accuracy"
        parsed = token.upper()
        valid = parsed in tuple("ABCD"[:len(doc["options"])])
    return {
        "answer": answer,
        "parsed_answer": parsed if valid else None,
        "parse_error": not valid,
        "metric": metric,
        "score": float(scored[metric]),
    }


@torch.inference_mode()
def generate_predictions(model, by_scene, settings, evaluator, frames, path):
    completed = set()
    if path.is_file():
        with path.open(encoding="utf-8") as file:
            completed = {json.loads(line)["id"] for line in file}

    model.set_training(False)
    internvl = model.model
    internvl.img_context_token_id = model.inputs.context_id
    tokenizer = model.inputs.tokenizer
    total = sum(len(questions) for questions in by_scene.values())
    with path.open("a", encoding="utf-8") as output, tqdm(total=total, initial=len(completed), unit="câu") as progress:
        for (source, scene), questions in sorted(by_scene.items()):
            pending = [doc for doc in questions if doc["id"] not in completed]
            if not pending:
                continue
            video = model.load_video(Path(settings["video_root"]) / source / f"{scene}.mp4", frames)
            pixels = video[0] if isinstance(video, tuple) else video
            with torch.autocast(model.device.type, dtype=torch.float16, enabled=model.fp16):
                features = model.extract_feature(video)
            for doc in pending:
                prompt = evaluator["vsibench_doc_to_text"](doc, {})
                formatted = model.inputs.build_prompt({"question": prompt}, frames)
                inputs = tokenizer(formatted, return_tensors="pt", add_special_tokens=False).to(model.device)
                if model.fp16:
                    torch.cuda.synchronize(model.device)
                started = perf_counter()
                tokens = internvl.generate(
                    **inputs,
                    pixel_values=pixels,
                    visual_features=features,
                    eos_token_id=model.inputs.stop_id,
                    pad_token_id=tokenizer.pad_token_id,
                    **settings["generation"],
                )
                if model.fp16:
                    torch.cuda.synchronize(model.device)
                seconds = perf_counter() - started
                answer = tokenizer.decode(tokens[0], skip_special_tokens=True)
                answer = answer.split(internvl.conv_template.sep.strip())[0].strip()
                row = {
                    "id": doc["id"],
                    "model": settings["model_variant"],
                    "dataset": source,
                    "scene_name": scene,
                    "question_type": doc["question_type"],
                    "question": doc["question"],
                    "prompt": prompt,
                    "ground_truth": str(doc["ground_truth"]),
                    "generation_seconds": round(seconds, 4),
                }
                row.update(score_prediction(evaluator, dict(doc, ground_truth=row["ground_truth"]), answer))
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                output.flush()
                progress.update(1)


def run_vsi_bench(model, checkpoint_path, settings, output_root):
    started = perf_counter()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.trainable_module.load_state_dict(checkpoint[model.checkpoint_key])
    with Path(checkpoint_path).open("rb") as file:
        checksum = hashlib.file_digest(file, "sha256").hexdigest()
    annotation_path = hf_hub_download(
        settings["dataset_id"], "test.jsonl", repo_type="dataset", revision=settings["dataset_revision"]
    )
    with Path(annotation_path).open(encoding="utf-8") as file:
        selected = select_questions(
            [json.loads(line) for line in file], settings["questions_per_type"], settings["seed"]
        )

    by_scene = defaultdict(list)
    for doc in selected:
        by_scene[(doc["dataset"], doc["scene_name"])].append(doc)
    scope = "full" if settings["questions_per_type"] is None else "subset"
    variant = settings["model_variant"]
    run_config = {
        **{name: checkpoint[name] for name in model.checkpoint_fields if name != "frames"},
        "scope": scope,
        "project_revision": settings["project_revision"],
        "dataset": settings["dataset_id"],
        "dataset_revision": settings["dataset_revision"],
        "evaluator_revision": settings["evaluator_revision"],
        "model_variant": variant,
        "checkpoint_sha256": checksum,
        "checkpoint_step": checkpoint["step"],
        "frames_per_video": settings["frames"],
        "seed": settings["seed"],
        "generation": settings["generation"],
        "question_ids": [doc["id"] for doc in selected],
    }
    serialized = json.dumps(run_config, indent=2, sort_keys=True)
    run_id = hashlib.sha256(serialized.encode()).hexdigest()[:12]
    output = Path(output_root) / f"{scope}-{variant}-{run_id}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_config.json").write_text(serialized, encoding="utf-8")
    print(f"VSI-Bench {scope} · {variant} · checkpoint bước {checkpoint['step']} · {len(selected)} câu")

    prepare_videos(by_scene, settings)
    evaluator = load_evaluator(settings["cache_dir"], settings["evaluator_revision"])
    predictions_path = output / "predictions.jsonl"
    inference_started = perf_counter()
    generate_predictions(model, by_scene, settings, evaluator, settings["frames"], predictions_path)
    inference_seconds = perf_counter() - inference_started
    with predictions_path.open(encoding="utf-8") as file:
        predictions = [json.loads(line) for line in file]
    scored = [{"question_type": row["question_type"], row["metric"]: row["score"]} for row in predictions]
    official = evaluator["vsibench_aggregate_results"](scored)
    task_table = pd.DataFrame(TASKS, columns=["group", "task", "scoring", "metric"]).set_index("metric")
    scores = task_table.assign(**{variant: pd.Series({key: official[key] for key in task_table.index})})
    scores.to_csv(output / "scores.csv")

    generation_seconds = sum(row["generation_seconds"] for row in predictions)
    diagnostics = pd.DataFrame([{
        "model": variant,
        "checkpoint_step": checkpoint["step"],
        "checkpoint_val_loss": checkpoint["val_loss"],
        "questions": len(predictions),
        "parse_errors": sum(row["parse_error"] for row in predictions),
        "mean_generation_seconds": round(generation_seconds / len(predictions), 3),
        "total_generation_seconds": round(generation_seconds, 3),
        "inference_pass_seconds": round(inference_seconds, 3),
        "benchmark_elapsed_seconds": round(perf_counter() - started, 3),
    }])
    diagnostics.to_csv(output / "diagnostics.csv", index=False)
    return scores, diagnostics, output
