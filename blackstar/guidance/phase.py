"""Exploratory analytic decomposition of the motion error on frozen harmonic models."""

import argparse
import json
import math
from pathlib import Path

import torch

from ..generalization.metrics import paired, stats
from ..generalization.partition import sha
from ..generalization.report import compact
from .reference import rollout
from .study import restore

RADII = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)


def parts(estimate, target):
    """[phases, steps, (q,v)]. Radial and angular terms add to coordinate MSE."""
    if estimate.shape != target.shape or estimate.ndim != 3 or estimate.size(-1) != 2:
        raise ValueError("expected two matching [phases, time, 2] tensors")
    a, b = estimate.double(), target.double()
    r, s = a.norm(dim=-1), b.norm(dim=-1)
    radial = (r - s).square() / 2

    # At zero radius the angular term is zero, regardless of the unit vector chosen.
    def unit(x, length):
        return x / torch.where(length == 0, 1.0, length).unsqueeze(-1)

    angular = (unit(a, r) - unit(b, s)).square().sum(-1) * r * s / 2
    direct = (a - b).square().mean(-1)
    torch.testing.assert_close(radial + angular, direct, atol=2e-14, rtol=1e-11)
    return {
        "rmse": direct.mean().sqrt().item(),
        "radial_mse": radial.mean().item(),
        "phase_mse": angular.mean().item(),
        "energy_mae": ((r.square() - s.square()).abs() / 2).mean().item(),
    }


def trajectory(radius, phases, steps, angle):
    phi = torch.arange(phases, dtype=torch.double)[:, None] * math.tau / phases
    phi = phi + torch.arange(steps + 1, dtype=torch.double)[None, :] * angle
    return radius * torch.stack((phi.cos(), -phi.sin()), -1)


@torch.no_grad()
def study(root, published):
    plan = published["config"]
    h = plan["training"]["dt"]
    n = plan["evaluation"]["phases"]
    horizons = plan["evaluation"]["horizons"]
    seeds = plan["seeds"]
    maximum = max(horizons)

    def paths(angle):
        return torch.stack([trajectory(a, n, maximum, angle) for a in RADII])

    truth = paths(h)

    def metrics(estimates):
        return {
            str(a): {str(k): parts(p[:, 1 : k + 1], q[:, 1 : k + 1]) for k in horizons}
            for a, p, q in zip(RADII, estimates, truth, strict=True)
        }

    controls = {
        "exact": metrics(truth),
        "midpoint": metrics(paths(2 * math.atan(h / 2))),
        "stationary": metrics(paths(0)),
    }
    initial = truth[:, :, 0].float().flatten(0, 1)
    start = initial.new_zeros((len(initial), 1))
    scores = {}
    for method in plan["methods"]:
        scores[method] = []
        for seed in seeds:
            name = f"{method}-{seed}"
            model, meta = restore(root / "harmonic" / name / "model.pt")
            if meta != published["runs"]["harmonic"][name]["meta"]:
                raise ValueError("harmonic model does not match the original study")
            estimates = rollout(model, start, initial, h, maximum).reshape_as(truth)
            scores[method].append(metrics(estimates))

    summary = {}
    for a, by_time in controls["exact"].items():
        summary[a] = {}
        for k, fields in by_time.items():
            current = {}
            for field in fields:
                values = {m: [run[a][k][field] for run in runs] for m, runs in scores.items()}
                current[field] = {
                    m: {**stats(xs), "difference": paired(xs, values["data"])}
                    for m, xs in values.items()
                }
            summary[a][k] = current
    return {
        "radii": RADII,
        "config_sha256": sha(plan),
        "seeds": seeds,
        "controls": controls,
        "paired": summary,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    published = json.loads(Path("results/v05/guidance.json").read_text())
    compact(args.output, study(args.root, published))


if __name__ == "__main__":
    main()
