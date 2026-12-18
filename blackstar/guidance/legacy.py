"""Instrument the original oscillator study at every update without changing its loss."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import write
from ..generalization.train import digest_weights
from ..mechanics import smooth_mlp
from ..objectives import Objective
from ..oscillator import energy, midpoint_residual, trajectories
from ..training import load, save
from .objectives import cosine, gradients
from .reference import angle_summary


def fit(directory, seed, method, steps=300):
    torch.manual_seed(seed)
    model = smooth_mlp(2, 2, 24)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    mode, targets = method.split("-", 1)
    terms = [] if targets == "data" else targets.split("+")
    objective = Objective(dict.fromkeys(terms, 0.2), mode=mode)
    trace = []
    partial = []

    def transition(x):
        return x + 0.1 * model(x)

    for i in range(steps):
        z = trajectories(torch.rand(32) * 0.5 + 0.5, 2 * torch.pi * torch.rand(32), 2, 0.1)
        x, y = z.unbind(1)
        pred = transition(x)
        errors = {
            "data": pred - y,
            "equation": midpoint_residual(x, pred, 0.1),
            "conservation": energy(pred) - energy(x),
            "symmetry": transition(-x) + pred,
        }
        # The objective and update use the archived code. Extra gradients have no optimizer state.
        g = gradients({k: v.square().mean() for k, v in errors.items()}, model.parameters())
        loss, log = objective(errors, model.parameters(), (i + 1) / steps, True)
        angles = {f"{a}_{b}": cosine(g[a], g[b]) for a, b in itertools.combinations(g, 2)}
        trace.append({"cosine": angles, "loss": log})
        if i in (0, steps // 2, steps - 1):
            partial.append(log)
        opt.zero_grad()
        loss.backward()
        opt.step()
    folder = directory / f"{method}-{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    path = folder / "model.pt"
    weights = digest_weights(model)
    save(
        path, {"state_dict": model.state_dict(), "method": method, "seed": seed, "steps": steps}
    )
    model = smooth_mlp(2, 2, 24)
    model.load_state_dict(load(path)["state_dict"])
    if digest_weights(model) != weights:
        raise ValueError("legacy restoration changed weights")
    scores = {}
    with torch.no_grad():
        for amp in (0.75, 1.25):
            truth = trajectories(
                torch.full((32,), amp), torch.arange(32) * torch.pi / 16, 65, 0.1
            )
            x = truth[:, 0]
            out = []
            for _ in range(64):
                x = transition(x)
                out.append(x)
            scores[str(amp)] = (
                (torch.stack(out, 1) - truth[:, 1:]).square().mean().sqrt().item()
            )
    record = {"seed": seed, "rmse": scores, "diagnostics": partial}
    write(folder / "trace.json", trace)
    return record, {
        "method": method,
        "seed": seed,
        "rmse": scores,
        "steps": steps,
        "checkpoint_sha256": file_sha(path),
        "weights_sha256": weights,
        "gradients": angle_summary(trace),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    original = json.loads(Path("results/constraints.json").read_text())
    summaries = []
    for name, prior in original.items():
        for seed in range(7, 12):
            measured, record = fit(args.directory, seed, name)
            record["historical_exact"] = measured == prior[seed - 7] if seed <= 9 else None
            summaries.append(record)
            print(name, seed, record["historical_exact"], flush=True)
    write(args.directory / "summary.json", summaries)


if __name__ == "__main__":
    main()
