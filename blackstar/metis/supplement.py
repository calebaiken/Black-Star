"""Descriptive post-registration breakdowns. No model fitting or decision changes."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from ..geometry.records import publish, read
from .analysis import grouped, interval, join
from .conjecture import METHODS
from .experiment import TASKS


def panels(records):
    results = {}
    for domain in ("A", "B"):
        runs = [r for r in records if r["domain"] == domain]
        results[domain] = {}
        for method in (*METHODS, "nearest"):
            routed = method == "nearest"
            trials = (
                [v["grade"] for r in runs for v in r["selections"]]
                if routed
                else [v[method] for r in runs for v in r["outcomes"]]
            )
            keys = (
                "success",
                "generated",
                "scored",
                "calls",
                "verified",
                "distinct",
                "independent",
                "independent_of_plant",
                "planted",
                "cpu",
                "generation_cpu",
            )
            totals = {k: sum(t[k] for t in trials) for k in keys}
            if routed:
                totals["routing"] = sum(v["routing"] for r in runs for v in r["selections"])
                totals["choices"] = dict(
                    Counter(v["action"] for r in runs for v in r["selections"])
                )
            totals["attempts"] = len(trials)
            results[domain][method] = totals
    return results


def breakdown(root, d):
    rows = read(root / f"{d}-confirmation.json.gz")
    runs = read(root / f"{d}-confirmation-predictions.json.gz")
    groups = [r["meta"]["group"] for r in rows]
    paired = join(d, rows, runs)
    success = {
        k: np.array([[float(v["success"]) for v in batch] for batch in batches])
        for k, batches in paired.items()
    }
    contrasts = {k: interval(grouped(s - success["metis"], groups)) for k, s in success.items()}
    strata = {}
    for attr in ("length",) if d == "proof" else ("family", "noise"):
        strata[attr] = {}
        for value in sorted({r["meta"][attr] for r in rows}):
            mask = [r["meta"][attr] == value for r in rows]
            actions = Counter(
                r["action"] for b in paired["metis"] for i, r in enumerate(b) if mask[i]
            )
            strata[attr][str(value)] = {
                "choices": dict(actions),
                "cases": sum(mask),
                "success": {
                    k: float(success[k][:, mask].mean()) for k in ("fixed", "metis", "tree")
                },
            }
    source = [r["fit"] for r in runs if r["arm"] == "pretrain"]
    forgetting = [
        {k: float(np.mean([r[i]["source"][k] for r in source])) for k in ("success", "brier")}
        for i in (0, 1)
    ]
    return {"vs_metis": contrasts, "strata": strata, "source_before_after": forgetting}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = {d: breakdown(args.root, d) for d in TASKS}
    result["panels"] = panels(read(args.root / "conjecture.json.gz"))
    publish(args.output, result)
