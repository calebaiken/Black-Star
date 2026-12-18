"""Five-seed extension of the hard-initial-condition oscillator PINN example."""

import argparse
import math
import time
from pathlib import Path

import torch

from ..fields import OscillatorPINN
from ..generalization.manifest import file_sha
from ..generalization.metrics import paired, stats
from ..generalization.report import compact
from ..generalization.train import digest_weights
from ..guidance.mechanics import classical
from ..guidance.objectives import cosine, gradients
from ..training import load, save

METHODS = ("data", "residual", "combined")
WINDOWS = {"interpolation": (0, 1), "extrapolation": (1, 2), "long": (2, 4)}


def evaluate(model):
    results = {}
    for name, (low, high) in WINDOWS.items():
        t = ((torch.arange(256 * (high - low), dtype=torch.float64) + 0.5) / 256 + low)[
            :, None
        ] * math.pi
        t.requires_grad_(True)
        x = model(t)
        v = torch.autograd.grad(x.sum(), t)[0]
        with torch.no_grad():
            results[name] = {
                "position_rmse": float((x - t.cos()).square().mean().sqrt()),
                "velocity_rmse": float((v + t.sin()).square().mean().sqrt()),
                "energy_mae": float((0.5 * (x.square() + v.square() - 1)).abs().mean()),
                "equation_rms": float(model.residual(t).square().mean().sqrt()),
            }
    return results


def control():
    # Grid centers used for evaluation occur at odd multiples of this half-step.
    z = torch.tensor([[1.0, 0.0]], dtype=torch.double)
    h = math.pi / 512
    path = []
    for i in range(2048):
        z = classical("harmonic", "rk4", z[:, :1] * 0, z, h)
        if i % 2 == 0:
            path.append(z[0, 0])
    delta = (
        torch.stack(path)
        - ((torch.arange(1024, dtype=torch.double) + 0.5) * math.pi / 256).cos()
    )
    return {
        key: float(delta[256 * a : 256 * b].square().mean().sqrt())
        for key, (a, b) in WINDOWS.items()
    }


def fit(path, method, seed, iterations=300):
    torch.manual_seed(seed)
    model = OscillatorPINN().double()
    initial = digest_weights(model)
    t = torch.linspace(0, math.pi, 64, dtype=torch.double)[:, None]
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        max_iter=iterations,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-12,
    )
    trace = []

    def closure():
        optimizer.zero_grad(set_to_none=True)
        losses = {
            "data": (model(t) - t.cos()).square().mean(),
            "residual": model.residual(t).square().mean(),
        }
        g = gradients(losses, model.parameters())
        trace.append(cosine(g["data"], g["residual"]))
        # The diagnostic on the unused term never enters the optimizer.
        loss = sum(losses.values()) if method == "combined" else losses[method]
        loss.backward()
        return loss

    start = time.perf_counter()
    optimizer.step(closure)
    elapsed = time.perf_counter() - start
    path.mkdir(exist_ok=False, parents=True)
    checkpoint = path / "model.pt"
    save(checkpoint, {"method": method, "seed": seed, "weights": model.state_dict()})
    restored = OscillatorPINN().double()
    restored.load_state_dict(load(checkpoint)["weights"])
    if digest_weights(model) != digest_weights(restored):
        raise ValueError("PINN restoration mismatch")
    return {
        "seed": seed,
        "method": method,
        "initial_sha256": initial,
        "weights_sha256": digest_weights(model),
        "checkpoint_sha256": file_sha(checkpoint),
        "seconds": elapsed,
        "closure_calls": len(trace),
        "gradient_cosine_per_closure": trace,
        "iterations": optimizer.state[next(model.parameters())]["n_iter"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "evaluation": evaluate(restored.eval()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    results = {
        method: [fit(args.root / f"{method}-{i}", method, i) for i in range(7, 12)]
        for method in METHODS
    }
    if any(len({r["initial_sha256"] for r in group}) != 1 for group in zip(*results.values())):
        raise ValueError("unpaired PINN initialization")
    summary = {}
    for name in WINDOWS:
        summary[name] = {}
        for metric in results["data"][0]["evaluation"][name]:
            values = {
                m: [r["evaluation"][name][metric] for r in runs] for m, runs in results.items()
            }
            summary[name][metric] = {
                k: {**stats(v), "difference": paired(v, values["data"])}
                for k, v in values.items()
            }
    compact(args.output, {"runs": results, "paired": summary, "rk4_position_rmse": control()})


if __name__ == "__main__":
    main()
