"""Measure differences against a trusted forecast archive. No grades or tolerance decisions."""

import argparse
import os
import platform
from pathlib import Path

import numpy as np
import torch

from blackstar.composition.physics_data import decode_array
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import STUDIES, Study

from .check_jepa_backbones import forecasts


def discrepancy(actual, archived):
    """Numerical differences count unequal values. The separate digest covers signed zeros."""
    if not actual or actual.keys() != archived.keys():
        raise ValueError("wrong panel set")
    metrics = {}
    changed = responses = 0

    def observe(field, a, b):
        if a.shape != b.shape or not a.size:
            raise ValueError("wrong shape")
        with np.errstate(invalid="raise", over="raise"):
            delta = np.abs(a - b)
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite difference")
        row = metrics.setdefault(field, {"count": 0, "unequal": 0, "max_abs": 0.0})
        row["count"] += a.size
        row["unequal"] += int(np.count_nonzero(delta))
        row["max_abs"] = max(row["max_abs"], float(delta.max()))

    for panel, a in actual.items():
        b = archived[panel]
        if (
            a.keys() != b.keys()
            or set(a["codes"]) != set(b["codes"])
            or set(a["codes"]) != {"current"}
        ):
            raise ValueError("wrong forecast fields")
        observe("current", *(decode_array(d["codes"]["current"]).numpy() for d in (a, b)))
        if set(a) == {"codes", "answers"}:
            for x, y in zip(a["answers"], b["answers"], strict=True):
                responses += 1
                changed += int(sha(x) != sha(y))
        elif set(a) == {"codes", "path", "extra"}:
            observe("path", decode_array(a["path"]).numpy(), decode_array(b["path"]).numpy())
            if a["extra"].keys() != b["extra"].keys():
                raise ValueError("wrong diagnostics")
            for key in a["extra"]:
                observe(key, *(np.asarray(d["extra"][key], dtype=float) for d in (a, b)))
        else:
            raise ValueError("unsupported output")
    digest = sha(actual)
    return {
        "panels": len(actual),
        "numeric": metrics,
        "answers": responses,
        "changed_answers": changed,
        "output_sha256": digest,
        "exact": digest == sha(archived),
    }


def compare(directory, study, stage, trusted, archive):
    plan = study.plan()
    step = str(plan["stages"][stage].get("steps", plan["training"]["steps"]))
    inputs = study.data(stage, "inputs")
    models = {}
    for name, outputs in forecasts(directory, study, stage, trusted, inputs):
        # Only after inference, read the prior forecast. Never open the scoring labels.
        saved = read(archive / f"{name}.json.gz")["outputs"][step]
        for row in saved.values():
            del row["codes"]["predicted"]
        require_hash(saved, trusted[name]["predictions_without_head_sha256"], name)
        models[name] = discrepancy(outputs, saved)
    return models


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backbones", type=Path, help="plain exports")
    parser.add_argument(
        "archive", type=Path, help="original run directory or matching strict replay"
    )
    parser.add_argument("output", type=Path, help="new diagnostic record")
    args = parser.parse_args()
    index = read(Path("results/jepa/deployment.json"))
    models = {}
    for name in STUDIES:
        models[name] = compare(
            args.backbones / name,
            Study(name),
            "confirm",
            index[name],
            args.archive / name / "predictions-confirm",
        )
        exact = sum(v["exact"] for v in models[name].values())
        print(name, exact, "of", len(models[name]), "models matched exactly")
    publish(
        args.output,
        {
            "models": models,
            "manifest_sha256": sha(index),
            "torch": str(torch.__version__),
            "platform": platform.system(),
            "architecture": platform.machine(),
            "requested_aten": os.environ.get("ATEN_CPU_CAPABILITY"),
            "reported_cpu": torch.backends.cpu.get_cpu_capability(),
            "threads": torch.get_num_threads(),
        },
    )


if __name__ == "__main__":
    main()
