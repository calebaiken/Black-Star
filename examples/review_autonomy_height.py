"""Audit frozen transfer and diagnose missed plan labels after height confirmation."""

import argparse
import json
from collections import Counter
from pathlib import Path

from blackstar.autonomy import height_score as score
from blackstar.autonomy.calculus import request
from blackstar.autonomy.design import ARCHIVE, Study
from blackstar.autonomy.height_data import CONFIG, PUBLIC, last_weights
from blackstar.generalization.manifest import file_sha
from blackstar.geometry.records import locked, publish, read, require_hash

from .diagnose_autonomy_plans import classify
from .repeat_autonomy import unpacked_hash
from .review_autonomy import audit_effects, require


def review(stage, work=None):
    plan = read(CONFIG)
    index = read(PUBLIC / "design/index.json")
    require_hash(plan, index["config_sha256"], "height configuration")
    weights = index["weights"][stage]
    require(weights == last_weights(stage, plan), "source weights")
    grid = score.jobs(plan, stage)
    if stage == "confirm":
        require(read(PUBLIC / "decision.json") == score.decision(), "confirmation schedule")
    folder = PUBLIC / stage
    record = read(folder / "analysis.json")
    require_hash({"index": index, "grid": grid, "stage": stage}, record["lock_sha256"], "seal")
    require(record["test_sha256"] == index["records"][stage + "_test"], "holdout inputs")
    effects = audit_effects(folder, plan, stage, score.contrasts(plan, stage))
    require_hash(effects, record["effects_sha256"], "height contrasts")
    forecasts = read(folder / "inference.json.gz")
    require(set(grid) == set(forecasts), "forecast coverage")
    require_hash(
        {k: v["outputs_sha256"] for k, v in forecasts.items()},
        record["outputs_sha256"],
        "height predictions",
    )
    schemes = read(folder / "schedules.json")
    expect = {k for k, (_, _, mode) in grid.items() if mode == "sweep"}
    require(set(schemes["mismatched_programs"]) == expect, "agreement coverage")
    require(schemes["comparisons"] == schemes["cases"] * len(expect), "agreement count")
    prior = ARCHIVE / "reach" / stage / "lock"
    rows = read(prior / "training.json.gz")
    mapping = {(r["name"], r["seed"]): r for r in rows}
    seeds = plan["stages"][stage]["seeds"]
    same = Counter()
    for seed in seeds:
        a, b = (mapping[f"upward{d}", seed] for d in (6, 10))
        for key in (
            "history_sha256",
            "initial_sha256",
            "rng_sha256",
            "optimizer_sha256",
            "order_sha256",
            "curve",
        ):
            same[key] += a[key] == b[key]
        for label in ("best", "last"):
            same[label] += (
                a["checkpoints"][label]["weights_sha256"]
                == b["checkpoints"][label]["weights_sha256"]
            )
    summary = {
        "paired_digest_matches": dict(same),
        "seeds": len(seeds),
        "jobs": len(grid),
        "effects": len(effects),
        "primary": sum(item["priority"] == "primary" for item in effects),
        "tensor_digests": len(set(weights.values())),
    }
    if work is None:
        return summary
    home = work / "height"
    inputs = locked(stage + "_test", home / "design")
    refs = locked(stage + "_reference", home / "design")
    require(read(home / "design/index.json") == index, "local height data")
    training = Study("reach", work / "reach").data(stage, "development")
    summary["maximum_training_height"] = max(
        request(**r["views"][0]).expression.depth - 1 for r in training["train"]
    )
    raw = home / stage / "predictions"
    require(
        unpacked_hash(raw / "observations.json.gz") == record["observations_sha256"], "scores"
    )
    local = read(raw / "complete.json")
    errors = {}
    for key, (name, seed, mode) in grid.items():
        path = raw / (key + ".json.gz")
        require(file_sha(path) == local[key]["file_sha256"], "local forecast bytes")
        predicted = read(path)["outputs"]
        require_hash(predicted, forecasts[key]["outputs_sha256"], "height output")
        if mode == "sweep":
            counts = Counter()
            for j, (pair, ref) in enumerate(zip(inputs, refs, strict=True)):
                for i, (item, answer) in enumerate(zip(pair, ref["answers"], strict=True)):
                    counts.update(classify(item, answer, predicted[2 * j + i]))
            errors[key] = dict(counts)
    summary["plan_diagnostic"] = errors
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    data = {stage: review(stage, args.work) for stage in ("pilot", "confirm")}
    if args.output:
        publish(args.output, data)
    print(json.dumps(data, indent=2))
