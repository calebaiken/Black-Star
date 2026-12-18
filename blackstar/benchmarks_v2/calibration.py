"""Separate calibration functions, simultaneous spatial bands and held-out dynamics."""

import argparse
import json
import math
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.metrics import paired, stats
from ..generalization.partition import sha
from ..generalization.report import compact
from ..guidance.reference import tensor_hash
from .functions import VIEWS, data, partitions
from .operator import VERSION, configuration, restore
from .spectral import evolve, rmse


def band_statistics(predictions, truth, floor):
    if (
        predictions.ndim != 3
        or predictions.shape[1:] != truth.shape
        or len(predictions) < 2
        or floor <= 0
    ):
        raise ValueError("expected [seeds, functions, positions] and positive spread floor")
    center = predictions.mean(0)
    spread = predictions.std(0).clamp_min(floor)
    ratio = (center - truth).abs() / spread
    return ratio.max(1).values, spread, center


def calibrate(scores, coverage):
    """Order statistic of held-out whole-function nonconformity scores."""
    if scores.ndim != 1 or not torch.isfinite(scores).all() or not 0 < coverage < 1:
        raise ValueError("invalid calibration scores or coverage")
    k = math.ceil((len(scores) + 1) * coverage)
    if k > len(scores):
        raise ValueError("too few calibration functions at this coverage")
    return {"count": len(scores), "rank": k, "multiplier": float(scores.kthvalue(k).values)}


def individual(pred, truth):
    return {
        "rmse": rmse(pred, truth),
        "relative_l2": float((pred - truth).norm() / truth.norm()),
        "mean_abs_mass_error": float((pred - truth).mean(1).abs().mean()),
    }


def evaluate(predictions, truth, calibration, floor):
    failures = [int(i) for i, v in enumerate(predictions) if not v.isfinite().all()]
    if failures:
        return {"failed_seed_indices": failures, "status": "nonfinite"}
    scores, spread, center = band_statistics(predictions, truth, floor)
    quantile = calibration["multiplier"]
    items = [individual(row, truth) for row in predictions]
    return {
        "scores": {k: stats([r[k] for r in items]) for k in items[0]},
        "ensemble": individual(center, truth),
        "predictions_sha256": tensor_hash(predictions),
        "coverage": float((scores <= quantile).double().mean()),
        "uncalibrated_coverage": float((scores <= 1.645).double().mean()),
        "mean_width": float((2 * quantile * spread).mean()),
        "pointwise_coverage": float(
            ((center - truth).abs() <= quantile * spread).double().mean()
        ),
    }


@torch.no_grad()
def rollouts(models, x, nu, horizons):
    paths = {i: [] for i in horizons}
    for model in models:
        z = x.float()
        for i in range(1, max(horizons) + 1):
            z = model(z, nu.float())
            if i in paths:
                paths[i].append(z.double())
    return {k: torch.stack(v) for k, v in paths.items()}


def ensemble(root, cfg, system):
    groups, records = {}, {}
    for method in cfg["methods"]:
        models = []
        for seed in cfg["seeds"]:
            name = f"{method}-{seed}"
            folder = root / system / name
            model, meta = restore(folder / "model.pt")
            fit = json.loads((folder / "fit.json").read_text())
            if (
                fit["meta"] != meta
                or meta["config_sha256"] != sha(cfg)
                or meta["step"] != cfg["steps"]
                or meta["method"] != method
                or meta["seed"] != seed
                or meta["system"] != system
                or file_sha(folder / "model.pt") != fit["file_sha256"]
            ):
                raise ValueError("mismatched field checkpoint")
            models.append(model)
            records[name] = fit
        groups[method] = models
    return groups, records


def study(root, system, cfg, rows):
    models, fits = ensemble(root, cfg, system)
    grids = {}
    for n in cfg["grids"]:
        calibration = {}
        checks = {}
        results = {}
        for split in ("calibration", *VIEWS):
            x, nu, targets, checks[split] = data(cfg, system, split, rows[split], n)
            predicted = {
                k: rollouts(group, x, nu, cfg["horizons"]) for k, group in models.items()
            }
            by_time = {}
            for steps, truth in targets.items():
                if split == "calibration":
                    calibration[steps] = {
                        method: calibrate(
                            band_statistics(paths[steps], truth, cfg["spread_floor"])[0],
                            cfg["coverage"],
                        )
                        for method, paths in predicted.items()
                    }
                    continue
                time = steps * cfg["dt"]
                controls = {"persistence": individual(x, truth)}
                for method, fft in (("finite_difference", False), ("spectral", True)):
                    controls[method] = individual(evolve(system, x, nu, time, fft), truth)
                learned = {
                    method: evaluate(
                        paths[steps], truth, calibration[steps][method], cfg["spread_floor"]
                    )
                    for method, paths in predicted.items()
                }
                both = {}
                if all("scores" in r for r in learned.values()):
                    both["fourier_minus_branch_trunk_rmse"] = paired(
                        learned["fourier"]["scores"]["rmse"]["values"],
                        learned["branch_trunk"]["scores"]["rmse"]["values"],
                    )
                by_time[steps] = {"controls": controls, "models": learned, **both}
            if split != "calibration":
                results[split] = by_time
        grids[n] = {"inputs": checks, "calibration": calibration, "results": results}
        print(system, n, flush=True)
    return {"fits": fits, "grids": grids}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = configuration()
    rows = partitions(cfg)
    frozen = json.loads(Path("results/v05/operator_freeze.json").read_text())
    if frozen != {
        "config_sha256": sha(cfg),
        "version": VERSION,
        "functions": {k: v.fingerprint() for k, v in rows.items()},
    }:
        raise ValueError("changed operator split")
    results = {s: study(args.root, s, cfg, rows) for s in cfg["systems"]}
    compact(args.output, {"config": cfg, "systems": results})


if __name__ == "__main__":
    main()
