"""VSI-Train-10k annotations and reproducible scene-level splits."""

import json
import random
from collections import defaultdict, deque
from pathlib import Path, PurePosixPath


def read_annotations(path):
    rows = []
    with Path(path).open(encoding="utf-8") as annotations:
        for index, line in enumerate(annotations):
            row = json.loads(line)
            video = PurePosixPath(row["video"])
            source = row["source"]
            # Group ScanNet's repeated scans of the same scene.
            scene = video.stem.split("_", 1)[0] if source == "scannet" else video.stem
            rows.append({
                "id": index,
                "video": video.as_posix(),
                "scene": f"{source}/{scene}",
                "task": row["question_type"],
                "question": row["question"].strip().removeprefix("<image>").lstrip(),
                "answer": str(row["ground_truth"]).strip(),
            })
    return rows


def stratified_sample(rows, limit, rng):
    if limit == 0 or limit >= len(rows):
        return rows
    by_task = defaultdict(list)
    for row in rows:
        by_task[row["task"]].append(row)
    queues = []
    for task in sorted(by_task):
        examples = by_task[task]
        rng.shuffle(examples)
        queues.append(deque(examples))
    rng.shuffle(queues)
    active = deque(queues)
    selected = []
    while len(selected) < limit:
        examples = active.popleft()
        selected.append(examples.popleft())
        if examples:
            active.append(examples)
    return selected


def make_splits(rows, settings):
    rng = random.Random(settings["seed"])
    scenes = sorted({row["scene"] for row in rows})
    rng.shuffle(scenes)
    val_count = round(len(scenes) * settings["val_scene_fraction"])
    val_scenes = set(scenes[:val_count])
    train = [row for row in rows if row["scene"] not in val_scenes]
    val = [row for row in rows if row["scene"] in val_scenes]
    return {
        "train": stratified_sample(train, settings["train_examples"], rng),
        "val": stratified_sample(val, settings["val_examples"], rng),
    }


def missing_videos(splits, root):
    return {
        row["video"]
        for rows in splits.values()
        for row in rows
        if not (root / row["video"]).is_file()
    }
