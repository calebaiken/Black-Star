"""Compare learned and classical one-step maps with 64-step free rollouts."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.operators import NeuralODE, rk4


def field(z, beta):
    q, p = z.unbind(-1)
    return torch.stack([p, -q - beta * q**3], -1)


def energy(z, beta):
    q, p = z.unbind(-1)
    return (q**2 + p**2) / 2 + beta * q**4 / 4


def propagate(step, z, n=64):
    out = []
    for _ in range(n):
        z = step(z)
        out.append(z)
    return torch.stack(out, 1)


def benchmark(beta, seed, steps, dt=0.1):
    torch.manual_seed(seed)

    def flow(z):
        return field(z, beta)

    def reference(z):
        if beta == 0:
            t = z.new_tensor(dt)
            q, p = z.unbind(-1)
            return torch.stack([q * t.cos() + p * t.sin(), p * t.cos() - q * t.sin()], -1)
        for _ in range(8):
            z = rk4(flow, z, dt / 8)
        return z

    states = torch.rand(1024, 2, dtype=torch.float64) * 2 - 1
    targets = reference(states)
    matrix = torch.linalg.lstsq(states, targets, driver="gels").solution
    model = NeuralODE().double()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for _ in range(steps):
        idx = torch.randint(len(states), (64,))
        pred = model(states[idx], dt)[:, 0]
        loss = ((pred - targets[idx]) / dt).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    with torch.no_grad():
        # All test initial states lie outside the training square.
        q = torch.linspace(1.1, 1.5, 32, dtype=states.dtype)
        start = torch.stack((q, torch.zeros_like(q)), -1)
        truth = propagate(reference, start)
        predictions = {
            "linear_fit": propagate(lambda z: z @ matrix, start),
            "euler": propagate(lambda z: z + dt * flow(z), start),
            "rk4": propagate(lambda z: rk4(flow, z, dt), start),
            "neural_ode": model(start, dt, 64),
        }
        report = {}
        for name, y in predictions.items():
            if not torch.isfinite(y).all():
                raise FloatingPointError(name)
            report[name] = {
                "rmse": (y - truth).square().mean().sqrt().item(),
                "relative_energy_mae": (energy(y, beta) / energy(start, beta)[:, None] - 1)
                .abs()
                .mean()
                .item(),
            }
        return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs/dynamics.json"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {
        "torch": str(torch.__version__),
        "seed": args.seed,
        "steps": args.steps,
        "harmonic": benchmark(0, args.seed, args.steps),
        "duffing": benchmark(1, args.seed, args.steps),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(report)
