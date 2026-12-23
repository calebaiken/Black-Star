"""Pilot-informed power and phase decomposition of the original closed H2 forecasts."""

import argparse
import csv
from pathlib import Path

import numpy as np

from blackstar.autonomy.evidence import collapse, report
from blackstar.geometry.records import publish, read, require_hash
from examples.audit_autonomy_groups import PUBLIC, locked, tensor
from examples.repeat_composition import require

WINDOWS = ((1, 8), (9, 32), (33, 96), (97, 192), (1, 192))
PAIRS = [
    *[
        (arm, "base")
        for arm in (
            "matched",
            "shuffled",
            "observable",
            "reconstruct",
            "propagate",
            "extended",
            "rotation",
        )
    ],
    ("matched", "shuffled"),
    ("matched", "observable"),
]


def fixed_radius(predicted, initial):
    """Use the measured starting amplitude. A zero prediction has no direction."""
    r = np.linalg.norm(predicted, axis=-1, keepdims=True)
    a = np.linalg.norm(initial, axis=-1)[:, None, None]
    resolvable = r >= 1e-10
    return np.where(resolvable, predicted * (a / np.maximum(r, 1e-10)), 0.0), ~resolvable[
        ..., 0
    ]


def split(f, y, initial):
    if f.shape != y.shape or f.ndim != 3 or f.shape[-1] != 2 or initial.shape != f[:, 0].shape:
        raise ValueError("unaligned forecasts")

    def power(x):
        return np.sum(x**2, axis=(1, 2))

    denominator = power(y)
    if (denominator <= 1e-12).any():
        raise ValueError("zero reference")
    p = power(f) / denominator
    inner = (f * y).sum(-1)
    c = inner.sum(-1) / denominator
    r, a = np.linalg.norm(f, axis=-1), np.linalg.norm(y, axis=-1)
    radial = ((r - a) ** 2).sum(-1) / denominator
    angular = 2 * (r * a - inner).sum(-1) / denominator
    err = power(f - y) / denominator
    restored, missing = fixed_radius(f, initial)
    half = power(f * 0.5 - y) / denominator
    closure = np.maximum(abs(err - 1 - p + 2 * c), abs(err - radial - angular))
    return {
        "power": p,
        "alignment": c,
        "mse": err,
        "nrmse": np.sqrt(err),
        "radial": radial,
        "angular": angular,
        "zero_beats": (1 < err).astype(float),
        "half_beats": (half < err).astype(float),
        "restored_mse": power(restored - y) / denominator,
        "half_mse": half,
        "unresolved": missing.mean(-1),
        "closure": closure,
    }


def evaluate(root, stage):
    folder = PUBLIC / "signals" / stage / "review"
    ledger = read(folder / "inference.json.gz")
    require_hash(
        {k: v["outputs_sha256"] for k, v in ledger.items()},
        read(folder / "analysis.json")["outputs_sha256"],
        "forecast inventory",
    )
    inputs = locked(root, "signals", stage, "test")
    refs = locked(root, "signals", stage, "reference")
    for name, metadata in ledger.items():
        filename = root / "signals" / stage / "predictions" / (name + ".json.gz")
        data = read(filename)["outputs"]
        require_hash(data, metadata["outputs_sha256"], name)
        cells = name.split("-")
        seed = int(cells[1]) if len(cells) > 1 else 0
        for panel in ("id", "scale", "frequency", "joint"):
            x = inputs[panel]
            f = tensor(data[panel]["path"])
            start = tensor(x["start"])
            require(
                np.array_equal(f[:, 0], start) and not tensor(x["drive"]).any(), "free start"
            )
            y = tensor(refs[panel]["states"])
            groups = refs[panel]["groups"]
            k = tensor(x["k"])
            require(
                len(y) == len(groups) * 4 and f.shape == y.shape == (len(k), 193, 2),
                "panel size",
            )
            for left, right in WINDOWS:
                scores = split(f[:, left : right + 1], y[:, left : right + 1], start)
                for i in range(len(y)):
                    yield {
                        "panel": f"{panel}_{left}_{right}",
                        "seed": seed,
                        "arm": cells[0],
                        "group": groups[i // 4],
                        "stratum": str(round(100 * float(k[i, 0]))),
                        "metrics": {key: float(values[i]) for key, values in scores.items()},
                    }


def index(file, prefix):
    with file.open(encoding="utf-8") as stream:
        rows = csv.DictReader(stream)
        return {
            (row["panel"].removesuffix("_1_192"), row["arm"], row["seed"]): float(row[prefix])
            for row in rows
            if (prefix == "nrmse" and row["panel"].endswith("_1_192"))
            or (prefix == "state_nrmse" and row["panel"] not in ("forced", "corrected"))
        }


def review(root, destination):
    plan = read(Path("configs/autonomy_signals.json"))
    require_hash(
        plan, read(PUBLIC / "signals/design/index.json")["config_sha256"], "configuration"
    )
    destination.mkdir(parents=True, exist_ok=False)
    for stage in ("pilot", "confirm"):
        groups = collapse(evaluate(root, stage))
        closure = max(row["metrics"]["closure"] for row in groups.values())
        require(closure < 1e-10, "decomposition")
        contrasts = [
            (f"joint_{l}_{r}", a, b, metric, metric == "alignment", "exploratory")
            for l, r in WINDOWS
            for a, b in PAIRS
            for metric in (
                "mse",
                "radial",
                "angular",
                "power",
                "alignment",
                "restored_mse",
                "half_mse",
            )
        ]
        dest = destination / stage
        dest.mkdir()
        info = report(dest, groups, plan, stage, contrasts)
        first = index(PUBLIC / "signals" / stage / "review/per_seed.csv", "state_nrmse")
        again = index(dest / "per_seed.csv", "nrmse")
        require(first.keys() == again.keys() and first, "forecast coverage")
        peak = max(abs(v - again[k]) for k, v in first.items())
        require(peak < 1e-12, "first result changed")
        record = {
            "cells": len(groups),
            "max_group_closure": closure,
            "per_seed": len(first),
            "max_gap": peak,
            **info,
        }
        publish(dest / "audit.json", record)
        print(stage, record)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.first, args.output)
