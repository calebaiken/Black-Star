"""Aggregate a complete evaluation with paired seed differences and censoring."""

import argparse
import json
from pathlib import Path

from .dataset import TESTS, VIEWS
from .inference import MODULAR
from .metrics import TRACES, paired, rate, stats
from .schedule import NANO, SMALL
from .train import configuration

METHODS = NANO + SMALL + MODULAR
BASELINES = {k: "mixed" for k in SMALL if k != "mixed"} | {
    "B_rotary": "A_baseline",
    "C_scalar": "B_rotary",
    "D_extract": "B_rotary",
    "E_exact_arithmetic": "D_extract",
    "F_mlp": "F_nmu",
    "F_nalu": "F_nmu",
    "G_mlp": "F_mlp",
    "G_nalu": "F_nalu",
    "G_nmu": "F_nmu",
    "J_hybrid": "G_nmu",
}
COMPONENTS = (
    "product",
    "decrement",
    "numeric_pair",
    "assembled",
    "coefficient",
    "degree",
    "variable",
    "offset",
    "parse",
    "joint",
    "readable",
    "product_absolute_error",
    "decrement_absolute_error",
    "rounded_product",
    "rounded_decrement",
    "rounded_joint",
)
GROUPS = (
    "train",
    "validation",
    "test",
    "mono_test",
    "structural_test",
    *TESTS,
    *("paired_" + v for v in VIEWS),
)


def compare(values, baseline=None):
    record = stats(values)
    if baseline is not None and None not in baseline:
        record["paired_difference"] = paired(values, baseline)
    return record


def aggregate(runs, lock):
    seeds = configuration()["seeds"]
    if [r["seed"] for r in runs] != seeds or len({r["dataset_sha256"] for r in runs}) != 1:
        raise ValueError("missing, unpaired or mismatched evaluations")

    def scores(method, split):
        data = [r["methods"][method]["scores"][split] for r in runs]
        if len({row["n"] for row in data}) != 1:
            raise ValueError("seed-dependent sample sizes")
        return data

    def numbers(method, group, metric):
        if method is None:
            return None
        return [rate(s, metric) for s in scores(method, group)]

    results = {}
    for method in METHODS:
        baseline = BASELINES.get(method)
        entry = {"paired_with": baseline, "splits": {}}
        for split in GROUPS:
            record = {"n": scores(method, split)[0]["n"]}
            metrics = ("exact", "equivalent", "verified", "produced", "selective_accuracy")
            if split in (
                "mono_test",
                "combination",
                "degree",
                "gap",
                "magnitude",
                "train",
                "validation",
            ):
                metrics += COMPONENTS + TRACES
            for metric in metrics:
                values = numbers(method, split, metric)
                if None not in values:
                    record[metric] = compare(values, numbers(baseline, split, metric))
            entry["splits"][split] = record

        def gap(name, split):
            if name is None:
                return None
            return [
                a - b
                for a, b in zip(
                    numbers(name, "train", "equivalent"), numbers(name, split, "equivalent")
                )
            ]

        for split in ("degree", "test", "combination"):
            entry["gap_" + split] = compare(gap(method, split), gap(baseline, split))
        if method in NANO + SMALL:

            def logs(name):
                return [lock["runs"][f"{name}-{s}"] for s in seeds]

            for metric in [
                "easy_forgetting",
                "seconds",
                "tokens",
                "answer_tokens",
                "parameters",
            ]:
                entry[metric] = compare(
                    [r[metric] for r in logs(method)],
                    [r[metric] for r in logs(baseline)] if baseline else None,
                )
            times = [r["first_90"] for r in logs(method)]
            entry["first_90"] = {"step": times, "reached": sum(t is not None for t in times)}
        results[method] = entry
    return {"seeds": seeds, "dataset_sha256": runs[0]["dataset_sha256"], "methods": results}


def compact(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scored", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    runs = [
        json.loads((args.scored / str(seed) / "scores.json").read_text())
        for seed in configuration()["seeds"]
    ]
    table = aggregate(runs, json.loads(args.lock.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    compact(args.output / "scores.json", runs)
    compact(args.output / "comparisons.json", table)
