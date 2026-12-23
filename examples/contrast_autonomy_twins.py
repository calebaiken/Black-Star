"""Post-fit check of the distinguishing signal in frozen conditional force estimates."""

import argparse
from pathlib import Path

import numpy as np

from blackstar.autonomy.evidence import collapse, report
from blackstar.geometry.records import publish, read, require_hash
from examples.audit_autonomy_groups import PUBLIC, locked, tensor
from examples.repeat_composition import require


def split(target, prediction):
    """Each array is [first-observation class, member, flattened query components]."""
    if target.shape != prediction.shape or target.ndim != 3 or target.shape[1] < 2:
        raise ValueError("expected paired episode vectors")

    def mean(a):
        return np.mean(a, axis=(1, 2))

    f = target - target.mean(axis=1, keepdims=True)
    p = prediction - prediction.mean(axis=1, keepdims=True)
    total = mean((target - prediction) ** 2)
    common = mean((target - prediction).mean(axis=1, keepdims=True) ** 2)
    within = mean((f - p) ** 2)
    denominator = mean(f**2)
    require(np.min(denominator) > 1e-16, "indistinguishable force probes")
    rmse = np.sqrt(((prediction - target) ** 2).mean(axis=2))
    baseline = np.sqrt((target**2).mean(axis=2))
    return {
        "total": total,
        "within": within,
        "common": common,
        "floor": denominator,
        "skill": 1 - within / denominator,
        "gain": mean(p * f) / denominator,
        "rmse": rmse.mean(1),
        "nrmse": (rmse / np.maximum(1e-12, baseline)).mean(1),
        "closure": np.abs(total - common - within),
    }


def jobs(root, stage):
    stage_root = PUBLIC / "laws" / stage / "review"
    ledger = read(stage_root / "inference.json.gz")
    manifest = read(stage_root / "analysis.json")
    require_hash(
        {k: v["outputs_sha256"] for k, v in ledger.items()},
        manifest["outputs_sha256"],
        "inference",
    )
    for job, info in ledger.items():
        parts = job.split("-")
        system, arm = parts[0].split("_")
        if arm == "known":
            continue
        data = read(root / "laws" / stage / "predictions" / (job + ".json.gz"))["outputs"]
        require_hash(data, info["outputs_sha256"], job)
        yield system, arm, int(parts[1]) if len(parts) > 1 else 0, data


def analyze(root, stage):
    refs = locked(root, "laws", stage, "reference")
    # A graph class is a pair of matched laws. The two classes share one layout.
    for system, arm, seed, data in jobs(root, stage):
        for panel, r in data.items():
            ref = refs[system][panel]
            size = ref["twins"]
            keys = ref["groups"][::size]
            require(ref["groups"] == [g for g in keys for _ in range(size)], "broken class")
            if system == "graph":
                require(keys[::2] == keys[1::2], "broken physical groups")
                coeff = tensor(ref["coefficients"])
                # First law of each pair is constant or Gaussian with this sign.
                signs = coeff[:, 0] + coeff[:, 3]
                require(bool(np.all(signs[::4] > 0) and np.all(signs[2::4] < 0)), "sign")

            def vectors(item, keys=keys, size=size):
                return tensor(item["forces"]).reshape(len(keys), size, -1)

            target = vectors(ref)
            predicted = vectors(r)
            measurements = split(target, predicted)
            if arm in ("initial", "sparse1"):
                require(
                    np.array_equal(predicted[:, 0:1].repeat(size, axis=1), predicted),
                    "nonidentical estimates on identical probes",
                )
                require(
                    np.max(np.abs(measurements["skill"])) < 1e-12, "unexpected initial skill"
                )
            for i, key in enumerate(keys):
                extras = (
                    ["_attractive" if i % 2 == 0 else "_repulsive"] if system == "graph" else []
                )
                for suffix in ["", *extras]:
                    name = f"{system}_{panel}{suffix}"

                    yield {
                        "group": key,
                        "seed": seed,
                        "panel": name,
                        "arm": arm,
                        "metrics": {k: float(row[i]) for k, row in measurements.items()},
                    }


def review(first, output):
    plan = read(Path("configs/autonomy_laws.json"))
    config = read(PUBLIC / "laws/design/index.json")
    require_hash(plan, config["config_sha256"], "setup")
    output.mkdir(parents=True, exist_ok=False)
    for stage in ("pilot", "confirm"):
        records = list(analyze(first, stage))
        groups = collapse(records)
        contrasts = []
        for panel in sorted({r["panel"] for r in records}):
            for name in plan["models"][panel.split("_")[0]] + ["sparse9"]:
                if name == "initial":
                    continue
                for metric in ("skill", "total", "nrmse"):
                    baseline = "sparse1" if name == "sparse9" else "initial"
                    contrasts.append(
                        (panel, name, baseline, metric, metric == "skill", "exploratory")
                    )
        largest = max(row["metrics"]["closure"] for row in records)
        require(largest < 1e-10, "projection failed to close")
        dest = output / stage
        dest.mkdir()
        info = report(dest, groups, plan, stage, contrasts)
        publish(
            dest / "audit.json",
            {"max_closure": largest, "rows": len(records), "group_cells": len(groups), **info},
        )
        print(stage, largest, len(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.first, args.output)
