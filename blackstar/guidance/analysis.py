"""Paired differences and cross-system checks of gradient-conflict predictiveness."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from ..generalization.manifest import file_sha
from ..generalization.metrics import paired, stats
from ..generalization.partition import sha
from ..generalization.report import compact
from .models import LOSS_METHODS
from .objectives import active
from .study import configuration


def correlations(x, y):
    from scipy.stats import spearmanr

    x, y = map(np.asarray, (x, y))
    if np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"spearman": None, "pearson": None}
    return {
        "spearman": float(spearmanr(x, y).statistic),
        "pearson": float(np.corrcoef(x, y)[0, 1]),
    }


def conflict_analysis(runs, systems, seeds, window):
    """One row per system, auxiliary objective and seed. Outcome uses the data control."""
    rows = []
    for system in systems:
        data = runs[system]
        for method in LOSS_METHODS[1:]:
            for seed in seeds:
                entry = data[f"{method}-{seed}"]
                base = data[f"data-{seed}"]["evaluation"]["extrapolation"]["64"]["rmse"]
                error = entry["evaluation"]["extrapolation"]["64"]["rmse"]
                neg = [
                    entry["gradients"]["data_" + k][window]["negative"] for k in active(method)
                ]
                if error is None or base is None or None in neg:
                    raise ValueError("undefined primary score or conflict fraction")
                rows.append((system, method, seed, mean(neg), math.log(error / base)))
    x = np.array([r[3] for r in rows])
    y = np.array([r[4] for r in rows])
    domain = np.array([r[0] for r in rows])
    xc, yc = x.copy(), y.copy()
    pred, baseline = np.empty_like(y), np.empty_like(y)
    per = {}
    for name in systems:
        held = domain == name
        per[name] = correlations(x[held], y[held])
        xc[held] -= xc[held].mean()
        yc[held] -= yc[held].mean()
        matrix = np.stack((np.ones(len(x)), x), axis=1)
        weights = np.linalg.lstsq(matrix[~held], y[~held], rcond=None)[0]
        pred[held] = matrix[held] @ weights
        baseline[held] = y[~held].mean()

    def metrics(yhat):
        return {
            "rmse": float(np.sqrt(np.mean((yhat - y) ** 2))),
            "mae": float(np.mean(np.abs(yhat - y))),
            "sign_accuracy": float(np.mean((yhat > 0) == (y > 0))),
        }

    return {
        "count": len(y),
        "pooled": correlations(x, y),
        "centered_by_system": correlations(xc, yc),
        "by_system": per,
        "held_system_prediction": metrics(pred),
        "held_system_constant": metrics(baseline),
    }


def paired_summary(runs, plan):
    result = {}
    for system, records in runs.items():
        entries = {}
        for method in plan["methods"]:
            selected = [records[f"{method}-{seed}"] for seed in plan["seeds"]]
            controls = [records[f"data-{seed}"] for seed in plan["seeds"]]
            report = {
                "fit_seconds": stats([r["fit_seconds"] for r in selected]),
                "parameters": selected[0]["meta"]["parameters"],
            }
            for split, groups in selected[0]["evaluation"].items():
                table = {}
                for horizon, keys in groups.items():
                    scores = {}
                    for name in keys:
                        values = [r["evaluation"][split][horizon][name] for r in selected]
                        if None in values:
                            scores[name] = {"values": values, "failed": values.count(None)}
                            continue
                        item = stats(values)
                        if name == "rmse":
                            reference = [
                                r["evaluation"][split][horizon][name] for r in controls
                            ]
                            item["difference"] = paired(values, reference)
                        scores[name] = item
                    table[horizon] = scores
                report[split] = table
            entries[method] = report
        result[system] = entries
    return result


def read(path):
    return json.loads(path.read_text())


def collect(root, legacy, output):
    plan = configuration()
    output.mkdir(exist_ok=True, parents=True)
    rows, reference, inputs, cosines = {}, {}, {}, {}
    for system in plan["systems"]:
        path = root / system
        reference[system] = read(path / "reference.json")
        inputs[system] = {
            str(seed): read(path / f"training-{seed}.json") for seed in plan["seeds"]
        }
        runs = {}
        for seed in plan["seeds"]:
            initial = set()
            for method in plan["methods"]:
                name = f"{method}-{seed}"
                folder = path / name
                record = read(folder / "summary.json")
                meta = record["meta"]
                if (
                    meta["train_sha256"] != inputs[system][str(seed)]["sha256"]
                    or meta["config_sha256"] != sha(plan)
                    or record["checkpoint_sha256"] != file_sha(folder / "model.pt")
                ):
                    raise ValueError("training record changed")
                if method in LOSS_METHODS + ("neural_ode", "parity"):
                    initial.add(meta["initial_sha256"])
                history = read(folder / "trace.json")
                if (
                    record["trace_sha256"] != sha(history)
                    or len(history) != plan["training"]["steps"]
                ):
                    raise ValueError("incomplete or changed gradient trace")
                record["mean_effective_weights"] = {
                    k: mean(h["effective_weight"][k] for h in history)
                    for k in history[0]["effective_weight"]
                }
                key = f"{system}/{name}"
                cosines[key] = {
                    k: [
                        round(h["cosine"][k], 7) if h["cosine"][k] is not None else None
                        for h in history
                    ]
                    for k in history[0]["cosine"]
                }
                runs[name] = record
            if len(initial) != 1:
                raise ValueError("initialization not matched")
        rows[system] = runs
    old = read(legacy / "summary.json")
    if len(old) != 35:
        raise ValueError("expected five seeds for each of seven legacy methods")
    for row in old:
        name = f"{row['method']}-{row['seed']}"
        history = read(legacy / name / "trace.json")
        if len(history) != 300 or row["checkpoint_sha256"] != file_sha(
            legacy / name / "model.pt"
        ):
            raise ValueError("legacy record changed")
        cosines["legacy/" + name] = {
            k: [
                round(h["cosine"][k], 7) if h["cosine"][k] is not None else None
                for h in history
            ]
            for k in history[0]["cosine"]
        }
    conflict = {
        k: conflict_analysis(rows, plan["systems"], plan["seeds"], k)
        for k in ("first100", "all")
    }
    record = {
        "config": plan,
        "reference": reference,
        "training": inputs,
        "legacy": old,
        "runs": rows,
    }
    compact(output / "guidance.json", record)
    compact(
        output / "guidance_comparisons.json",
        {"paired": paired_summary(rows, plan), "conflict": conflict},
    )
    with (output / "gradient_cosines.json.gz").open("xb") as f:
        f.write(
            gzip.compress(
                json.dumps(
                    cosines, allow_nan=False, separators=(",", ":"), sort_keys=True
                ).encode(),
                mtime=0,
            )
        )
    print(
        "systems",
        len(rows),
        "fits",
        len(cosines),
        "legacy exact",
        sum(r["historical_exact"] is True for r in old),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("legacy", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    collect(args.root, args.legacy, args.output)
