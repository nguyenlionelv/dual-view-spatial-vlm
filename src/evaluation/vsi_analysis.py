"""Summarize saved VSI-Bench answers without running model inference."""

import json
from pathlib import Path

import pandas as pd


def read_predictions(path):
    with Path(path).open(encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def prediction_frame(predictions):
    frame = pd.DataFrame(predictions).set_index("id", verify_integrity=True)
    frame["task"] = frame.question_type.str.replace(r"_(easy|medium|hard)$", "", regex=True)
    frame["video"] = list(zip(frame.dataset, frame.scene_name))
    return frame


def summarize_answers(frame):
    valid = ~frame.parse_error
    numeric = frame.metric.ne("accuracy")
    exact = frame.score.eq(1).copy()
    exact.loc[numeric] = pd.to_numeric(frame.loc[numeric, "parsed_answer"]).eq(
        pd.to_numeric(frame.loc[numeric, "ground_truth"])
    )
    return {
        "questions": len(frame),
        "videos": frame.video.nunique(),
        "valid_answers": int(valid.sum()),
        "exact_answers": int((valid & exact).sum()),
        "valid_nonexact": int((valid & ~exact).sum()),
        "parse_errors": int(frame.parse_error.sum()),
    }


def answer_counts(frame, column):
    rows = {key: summarize_answers(group) for key, group in frame.groupby(column)}
    columns = ["questions", "videos", "valid_answers", "exact_answers", "valid_nonexact", "parse_errors"]
    return pd.DataFrame.from_dict(rows, orient="index", columns=columns).rename_axis(column)


def distance_errors(frame):
    distance = frame.loc[frame.task.eq("object_abs_distance")]
    target = pd.to_numeric(distance.ground_truth)
    predicted = pd.to_numeric(distance.parsed_answer).where(~distance.parse_error)
    error = predicted - target
    ranges = {
        "all": target.notna(),
        "d < 1": target.lt(1),
        "1 <= d < 5": target.ge(1) & target.lt(5),
        "5 <= d <= 10": target.between(5, 10),
        "d > 10": target.gt(10),
    }
    rows = []
    for label, mask in ranges.items():
        signed = error[mask]
        absolute = signed.abs()
        # A20 uses all questions in the bin; invalid predictions never pass.
        hits = absolute.div(target[mask]).le(0.2 + 1e-10)
        rows.append({
            "distance_range_m": label, "questions": len(signed), "valid_answers": signed.count(),
            "mae_m": absolute.mean(), "bias_m": signed.mean(), "median_absolute_error_m": absolute.median(),
            "p90_absolute_error_m": absolute.quantile(.9), "within_20pct": hits.sum(),
            "within_20pct_percent": 100 * hits.mean(),
        })
    return pd.DataFrame(rows).set_index("distance_range_m")


def analyze_predictions(predictions, output):
    """Write counts and errors for one run (full, subset or partially completed)."""
    frame = prediction_frame(predictions)
    tasks = answer_counts(frame, "task")
    tasks.loc["overall"] = summarize_answers(frame)
    direction = frame.loc[frame.task.eq("object_rel_direction")]
    levels = answer_counts(direction, "question_type")
    levels["accuracy_percent"] = 100 * levels.exact_answers / levels.questions
    tables = {
        "task_counts": tasks,
        "source_counts": answer_counts(frame, "dataset"),
        "direction_levels": levels,
        "distance_errors": distance_errors(frame),
    }
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(output / f"{name}.csv")
    return tables


def compare_predictions(baseline, candidate):
    """Compare per-question scores on matching IDs; expose unmatched coverage."""
    before, after = prediction_frame(baseline), prediction_frame(candidate)
    common = before.index.intersection(after.index)
    identity = ["dataset", "scene_name", "question_type", "question", "ground_truth", "metric"]
    pd.testing.assert_frame_equal(before.loc[common, identity], after.loc[common, identity])
    delta = after.score.loc[common] - before.score.loc[common]
    outcomes = pd.DataFrame({
        "paired_questions": 1, "score_higher": delta.gt(0),
        "score_equal": delta.eq(0), "score_lower": delta.lt(0),
    }, index=common)
    counts = outcomes.groupby(before.task.loc[common]).sum().astype(int)
    counts = counts.join(before.task.value_counts().rename("baseline_questions"), how="outer")
    counts = counts.join(after.task.value_counts().rename("candidate_questions"), how="outer").fillna(0).astype(int)
    counts.loc["overall"] = counts.sum()
    return counts
