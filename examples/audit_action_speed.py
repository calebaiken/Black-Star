"""Exploratory after pilot scoring. Predict winding analytically from the saved scalar MLP."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .review_geometry import ROOT, file_digest, load, require


def speed(parameters, action):
    """Manual forward tangent. Derivative of I f(I), with no torch model or autograd."""
    x = action[:, None]
    tangent = np.ones_like(x)
    for i in [0, 2, 4]:
        w = parameters[f"net.{i}.weight"].numpy().T
        b = parameters[f"net.{i}.bias"].numpy()
        x, tangent = x @ w + b, tangent @ w
        if i < 4:
            x = np.tanh(x)
            tangent *= 1 - x * x
    return x[:, 0] + action * tangent[:, 0]


def predicted_metrics(omega):
    """Rotation by h omega(I) at every step, starting at the exact phase."""
    error = omega - 1
    delta = error[:, None] * (0.1 * np.arange(1, 193))
    chord = (4 * np.sin(delta / 2) ** 2).mean(axis=1)
    return {
        "circular_mse": chord,
        "state_nrmse": np.sqrt(chord),
        "frequency_error": np.abs(error),
        "phase_drift": delta[:, -1],
    }


def run(root, stage):
    opts = load(Path("configs/geometry.json"))["study"][stage]
    first = ROOT / stage
    data = load(ROOT / "design" / f"{stage}_test.json.gz")
    saved = load(first / "evaluation/trajectories.json.gz")["harmonic"]["models"]
    fits = load(first / "training.json.gz")
    result = {}
    for method in ("action", "action_phase"):
        summaries = {}
        for seed in opts["seeds"]:
            name = f"harmonic_{method}-{seed}"
            path = root / stage / name / "last.pt"
            require(file_digest(path) == fits[name]["checkpoints"]["last"]["file_sha256"], name)
            params = torch.load(path, weights_only=True, map_location="cpu")["model"]
            rows = saved[method][str(seed)]["last"]
            splits = {}
            for split in ("id", "ood"):
                radii = np.array([r["radius"] for r in data[split]["oscillator"]]) / 10000.0
                omega = speed(params, 0.5 * radii * radii)
                if not np.all(np.abs(0.1 * omega) < np.pi / 2):
                    raise ArithmeticError("winding cannot be certified on this group")
                gaps = {}
                for metric, expected in predicted_metrics(omega).items():
                    y = np.array(rows[split][metric]).reshape(len(radii), 4)
                    gaps[metric] = float(np.abs(y - expected[:, None]).max())
                splits[split] = {
                    "omega": omega.tolist(),
                    "mean": float(omega.mean()),
                    "mean_absolute_error": float(np.mean(np.abs(omega - 1))),
                    "slower_than_true": int(np.sum(omega < 1)),
                    "max_gap": gaps,
                }
            summaries[str(seed)] = splits
        result[method] = summaries
    return {
        "stage": stage,
        "status": "exploratory after pilot scoring",
        "true_speed": 1.0,
        "group_order": "frozen amplitude descriptors for each split",
        "results": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit = run(args.archive, args.stage)
    with args.destination.open("x", encoding="utf-8") as f:
        json.dump(audit, f, allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")
    for key, arm in audit["results"].items():
        for role in ("id", "ood"):
            rate = [v[role]["mean"] for v in arm.values()]
            largest = max(max(v[role]["max_gap"].values()) for v in arm.values())
            print(key, role, np.mean(rate), largest)
