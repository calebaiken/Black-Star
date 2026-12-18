"""Matched initialization and minibatches, distinct training objectives."""

import argparse
import copy
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from blackstar import StateTransformer
from blackstar.oscillator import energy, midpoint_residual, trajectories

DT = 0.1
CONFIG = {"features": 2, "width": 32, "heads": 4, "layers": 2, "context": 16}


@torch.no_grad()
def evaluate(model, truth):
    model.eval()
    prediction = model.rollout(truth[:, :1], truth.size(1) - 1)
    initial = energy(truth[:, :1])
    return {
        "rollout_rmse": F.mse_loss(prediction, truth[:, 1:]).sqrt().item(),
        "mean_abs_relative_energy_error": (energy(prediction) / initial - 1)
        .abs()
        .mean()
        .item(),
    }


def run(steps=400, seed=7, output=None, ablate=False):
    if steps < 1:
        raise ValueError("steps must be positive")
    torch.manual_seed(seed)
    base = StateTransformer(**CONFIG)
    models = {"baseline": base, "guided": copy.deepcopy(base)}
    if ablate:
        models.update(midpoint=copy.deepcopy(base), energy=copy.deepcopy(base))
    optimizers = {
        name: torch.optim.AdamW(m.parameters(), lr=0.002) for name, m in models.items()
    }
    batches = torch.Generator().manual_seed(seed + 1)
    for _ in range(steps):
        a = 0.5 + 0.5 * torch.rand(32, generator=batches)
        phase = 2 * math.pi * torch.rand(32, generator=batches)
        states = trajectories(a, phase, CONFIG["context"] + 1, DT)
        inputs, targets = states[:, :-1], states[:, 1:]
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            prediction = model(inputs)
            loss = F.mse_loss(prediction, targets)
            if name in ("guided", "midpoint"):
                loss = loss + midpoint_residual(inputs, prediction, DT).square().mean()
            if name in ("guided", "energy"):
                loss = loss + 0.1 * F.mse_loss(energy(prediction), energy(inputs))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()

    report = {"seed": seed, "steps": steps, "dt": DT, "torch": str(torch.__version__)}
    phases = torch.arange(32) * (2 * math.pi / 32)
    for amplitude in (0.75, 1.25):
        truth = trajectories(torch.full_like(phases, amplitude), phases, 65, DT)
        report[str(amplitude)] = {
            name: evaluate(model, truth) for name, model in models.items()
        }
    if output is not None:
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            torch.save(
                {"state_dict": model.state_dict(), "config": CONFIG, "dt": DT},
                output / f"{name}.pt",
            )
        (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--ablate", action="store_true")
    torch.set_num_threads(1)
    print(json.dumps(run(**vars(parser.parse_args())), indent=2))
