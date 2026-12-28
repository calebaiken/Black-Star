"""Audit the public measurement records without fitting or opening any weight files.

Optionally inspect a local first-run directory and rerun the grouped analysis on
each per-example log. Scientific conclusions require reading the protocol too.
"""

import argparse
import csv
import json
import math
import random
import re
import statistics
import tempfile
from pathlib import Path
from types import SimpleNamespace

from blackstar.autonomy import order
from blackstar.autonomy.design import ARCHIVE, STUDIES, Study
from blackstar.autonomy.evidence import collapse, report
from blackstar.autonomy.run import Predictions, stable
from blackstar.autonomy.search_score import replay_proofs
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish, read, require_hash


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def hash_ok(text):
    return isinstance(text, str) and re.fullmatch("[a-f0-9]{64}", text) is not None


def close(a, b):
    return math.isclose(float(a), float(b), abs_tol=1e-12, rel_tol=1e-12)


def schedule(study, plan, stage, course=False):
    cfg = plan["stages"][stage]
    names = list(order.ARMS) if course else study.module().names(plan, stage)
    base = "order" if course else "autonomy"
    indices = study.index["records"]
    return {
        "stage": stage,
        "config_sha256": sha(plan),
        "design_sha256": sha(study.index),
        "development_sha256": indices[stage + "_development"],
        "banks_sha256": indices[stage + "_banks"],
        "cells": [
            [name, seed]
            for seed in cfg["seeds"]
            for name in random.Random(f"{base}-{seed}").sample(names, len(names))
        ],
        "prefixes": {},
        **({"order": True} if course else {}),
    }


def ledger(folder, study, plan, stage, course=False):
    grid = schedule(study, plan, stage, course)
    manifest = read(folder / "lock.json")
    rows = read(folder / "training.json.gz")
    require_hash(read(folder / "controls.json"), manifest["controls_sha256"], "controls")
    require_hash(rows, manifest["training_sha256"], "all fits")
    require_hash(grid, manifest["run_sha256"], "schedule")
    require(manifest["stage"] == stage and manifest["fits"] == len(rows), "stage length")
    require([[r["name"], r["seed"]] for r in rows] == grid["cells"], "fit schedule")
    require(
        manifest["runtime"]["threads"] == 1 and manifest["runtime"]["device"] == "cpu", "device"
    )
    training = plan["training"]
    steps = training["steps"]
    require(manifest["updates"] == steps * len(rows), "updates")
    for row in rows:
        opt = row["settings"]
        expected = {**training, "seed": row["seed"]}
        if study.name == "programs" and row["name"] == "small":
            expected["lr"] = plan["small_rate"]
        require(expected.items() <= opt.items() and opt["accumulate"] == 1, "optimizer")
        require_hash([opt["lr"]] * steps, row["rates_sha256"], "constant learning rate")
        require(
            row["run_sha256"] == sha(grid) and row["presentations"] == steps * opt["batch"],
            "exposure",
        )
        require(row["curve"][-1][0] == steps and row["labels"] > 0, "last step and labels")
        require(row["parameters"] > 0 and row["snapshot_cpu_s"]["last"] > 0, "parameters/time")
        require(row["resumed"] == (row["seed"] == grid["cells"][0][1]), "restart coverage")
        for key in (
            "initial",
            "optimizer",
            "order",
            "rng",
            "exposure",
            "history",
            "batch_multiset",
        ):
            require(hash_ok(row[key + "_sha256"]), key)
        require(row["checkpoints"]["last"]["step"] == steps, "incomplete checkpoints")
        for meta in row["checkpoints"].values():
            require(
                hash_ok(meta["weights_sha256"]) and hash_ok(meta["file_sha256"]), "checkpoint"
            )
    require(
        manifest["checkpoints"] == sum(len(r["checkpoints"]) for r in rows), "snapshot count"
    )
    check = order.Course if course else study.module()
    check.audit(stage, rows, plan)
    require_hash(rows, manifest["training_sha256"], "audit consistency")
    require(
        max(r["peak_bytes"] for r in rows) == manifest["peak_training_bytes"] < 3 * 1024**3,
        "memory",
    )
    return manifest, rows, grid


def audit_effects(folder, plan, stage, specs):
    """Recompute the pairing from per-seed CSVs independently of the group bootstrap."""
    effects = read(folder / "effects.json.gz")
    individual = table(folder / "per_seed.csv")
    index = {(r["panel"], r["arm"], int(r["seed"])): r for r in individual}
    require(len(index) == len(individual), "duplicate arm")
    paired = table(folder / "paired.csv")
    seeds = plan["stages"][stage]["seeds"]
    for item, csv_row, spec in zip(effects, paired, specs, strict=True):
        panel, arm, reference, metric, higher, priority = spec
        for field, value in zip(("panel", "arm", "reference", "metric"), spec[:4], strict=True):
            require(item[field] == value == csv_row[field], "different contrast")
        require(item["priority"] == priority == csv_row["priority"], "changed primary")
        require(item["direction"] == ("higher" if higher else "lower"), "direction")
        require(
            item["shape"][0] == len(seeds)
            and set(item["seed_differences"]) == set(map(str, seeds)),
            "seed set",
        )
        values = []
        for seed in seeds:
            pair = []
            for key in (arm, reference):
                r = index.get((panel, key, seed), index.get((panel, key, 0)))
                require(r and int(r["groups"]) == item["shape"][1], "group count")
                pair.append(float(r[metric]))
            diff = pair[0] - pair[1]
            require(
                close(diff, item["seed_differences"][str(seed)])
                and close(diff, csv_row[f"seed_{seed}"]),
                "seed difference",
            )
            values.append(diff)
        lo, hi = item["interval"]
        require(lo <= hi and close(lo, csv_row["low"]) and close(hi, csv_row["high"]), "limits")
        require(item["supported"] == (lo > 0 if higher else hi < 0), "interval sign")
        require(
            close(statistics.mean(values), item["mean"])
            and close(item["mean"], csv_row["mean"]),
            "paired effect",
        )
        require(close(statistics.stdev(values), item["sd"]), "seed standard deviation")
    return effects


def recount(records, folder, plan, stage, specs):
    with tempfile.TemporaryDirectory() as work:
        target = Path(work)
        report(target, collapse(records), plan, stage, specs)
        for name in ("per_seed.csv", "paired.csv", "means.csv"):
            require(table(target / name) == table(folder / name), "regenerated " + name)
        require(
            read(target / "effects.json.gz") == read(folder / "effects.json.gz"),
            "regenerated intervals",
        )


def detail(stage, study, plan, work, proofs):
    stage_root = study.archive / stage
    folder = stage_root / "review"
    summary = read(folder / "analysis.json")
    manifest, rows, grid = ledger(stage_root / "lock", study, plan, stage)
    require_hash(manifest, summary["lock_sha256"], "inference gate")
    require(
        summary["test_sha256"] == study.index["records"][stage + "_test"], "inference split"
    )
    module = study.module("_score")
    specs = list(module.contrasts(plan, stage))
    effects = audit_effects(folder, plan, stage, specs)
    require_hash(effects, summary["effects_sha256"], "contrasts")
    require(len(effects) == summary["effects"], "comparisons")
    jobs = Predictions(
        SimpleNamespace(study=study, plan=plan, stage=stage, cells=grid["cells"])
    ).jobs_by_name
    inferred = read(folder / "inference.json.gz")
    require(set(jobs) == set(inferred), "inference coverage")
    job_plan = {
        "jobs": list(jobs),
        "test_sha256": summary["test_sha256"],
        "lock_sha256": sha(manifest),
    }
    for job, rec in inferred.items():
        require(job == rec["job"] and rec["plan_sha256"] == sha(job_plan), "inference lock")
        require(
            hash_ok(rec["file_sha256"]) and rec["peak_bytes"] < 3 * 1024**3, "inference record"
        )
    require_hash(
        {k: v["outputs_sha256"] for k, v in inferred.items()},
        summary["outputs_sha256"],
        "outputs",
    )
    results = {
        "fits": len(rows),
        "updates": manifest["updates"],
        "checkpoints": manifest["checkpoints"],
        "restarts": sum(int(r["resumed"]) for r in rows),
        "training_values_sha256": sha(stable(rows)),
        "predictions": len(jobs),
        "effects": len(effects),
        "rows": summary["rows"],
        "primary": sum(item["priority"] == "primary" for item in effects),
        "positive": sum(
            item["priority"] == "primary" and item["supported"] for item in effects
        ),
    }
    if proofs and study.name in ("search", "routes"):
        verified = replay_proofs(folder / "proofs.json.gz")
        require(
            verified["verified_unique_proofs"] == summary["diagnostics"]["unique_proofs"],
            "proof count",
        )
        results.update(verified)
    if work:
        local = study.root / stage
        for row in rows:
            base = local / "training" / f"{row['name']}-{row['seed']}"
            require(read(base / "fit.json") == row, "fit metadata")
            for label, snapshot in row["checkpoints"].items():
                require(
                    file_sha(base / (label + ".pt")) == snapshot["file_sha256"],
                    "changed weights",
                )
        raw = local / "predictions"
        for name, rec in inferred.items():
            path = raw / (name + ".json.gz")
            require(file_sha(path) == rec["file_sha256"], "prediction file")
            require_hash(read(path)["outputs"], rec["outputs_sha256"], "prediction")
        observations = read(raw / "observations.json.gz")
        require_hash(observations, summary["observations_sha256"], "first scores")
        require(len(observations) == summary["rows"], "example counts")
        recount(observations, folder, plan, stage, specs)
    return results


def curriculum(study, plan, stage):
    pilot = study.archive / "pilot/lock"
    vals = [
        r["curve"][-1][1]["joint"]
        for r in read(pilot / "training.json.gz")
        if r["name"] == "pointer"
    ]
    home = study.archive / stage / "order"
    if statistics.mean(vals) <= 0.10:
        require(not home.exists(), "pilot validation gate")
        return None
    manifest, rows, grid = ledger(home / "lock", study, plan, stage, True)
    folder = home / "review"
    summary = read(folder / "summary.json")
    records = read(folder / "validation.json.gz")
    require_hash(records, summary["observations_sha256"], "validation rows")
    require_hash(stable(rows), summary["training_values_sha256"], "order fits")
    require(
        summary["gate"]["pilot_training_sha256"]
        == read(pilot / "lock.json")["training_sha256"],
        "gate",
    )
    specs = [
        (tier, arm, "pointer", m, m != "lost", "development")
        for tier in plan["tiers"]
        for arm in order.ARMS[1:]
        for m in ("before", "last", "gain", "lost", "recovered")
    ]
    effects = audit_effects(folder, plan, stage, specs)
    require_hash(effects, summary["effects_sha256"], "curriculum effects")
    recount(records, folder, plan, stage, specs)
    return {
        "fits": len(grid["cells"]),
        "updates": manifest["updates"],
        "checkpoints": manifest["checkpoints"],
        "restarts": sum(int(r["resumed"]) for r in rows),
        "effects": len(effects),
        "rows": len(records),
        "training_values_sha256": sha(stable(rows)),
    }


def review(studies=STUDIES, work=None, proofs=False, stages=("pilot", "confirm")):
    results = {}
    for name in studies:
        study = Study(name, (work or ARCHIVE) / name)
        plan = study.configuration()
        for stage in stages:
            if stage == "confirm":
                frozen = read(study.archive / "decision.json")
                grid = schedule(study, plan, stage)
                require_hash(grid, frozen["confirmation_sha256"], "confirmation")
                require(grid["cells"] == frozen["cells"], "confirmation grid")
                require_hash(
                    read(study.archive / "pilot/review/analysis.json"),
                    frozen["pilot_sha256"],
                    "pilot",
                )
                require_hash(
                    study.index, frozen["design_sha256"], "committed problem generation"
                )
            results[f"{name}/{stage}"] = detail(stage, study, plan, work, proofs)
            if name == "programs":
                extra = curriculum(study, plan, stage)
                if extra:
                    results[f"order/{stage}"] = extra
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", choices=STUDIES)
    parser.add_argument("--stage", choices=["pilot", "confirm"])
    parser.add_argument("--first", type=Path, help="original runs root, including raw outputs")
    parser.add_argument("--proofs", action="store_true", help="reverify every distinct success")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = review(
        [args.study] if args.study else STUDIES,
        args.first,
        args.proofs,
        [args.stage] if args.stage else ("pilot", "confirm"),
    )
    if args.output:
        publish(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
