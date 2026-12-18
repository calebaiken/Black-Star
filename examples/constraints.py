"""Paired harmonic one-step fits with free rollouts outside the training disk."""

import json

import torch

from blackstar.mechanics import smooth_mlp
from blackstar.objectives import Objective
from blackstar.oscillator import energy, midpoint_residual, trajectories


def fit(seed, terms, mode, steps):
    torch.manual_seed(seed)
    model = smooth_mlp(2, 2, 24)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    objective = Objective(dict.fromkeys(terms, 0.2), mode=mode)
    diagnostics = []

    def step(x):
        return x + 0.1 * model(x)

    for i in range(steps):
        z = trajectories(torch.rand(32) * 0.5 + 0.5, 2 * torch.pi * torch.rand(32), 2, 0.1)
        x, y = z.unbind(1)
        pred = step(x)
        errors = {
            "data": pred - y,
            "equation": midpoint_residual(x, pred, 0.1),
            "conservation": energy(pred) - energy(x),
            "symmetry": step(-x) + pred,
        }
        loss, log = objective(
            errors, model.parameters(), (i + 1) / steps, i in (0, steps // 2, steps - 1)
        )
        if log:
            diagnostics.append(log)
        opt.zero_grad()
        loss.backward()
        opt.step()
    scores = {}
    with torch.no_grad():
        for amp in (0.75, 1.25):
            truth = trajectories(
                torch.full((32,), amp), torch.arange(32) * torch.pi / 16, 65, 0.1
            )
            x = truth[:, 0]
            out = []
            for _ in range(64):
                x = step(x)
                out.append(x)
            scores[str(amp)] = (
                (torch.stack(out, 1) - truth[:, 1:]).square().mean().sqrt().item()
            )
    return {"seed": seed, "rmse": scores, "diagnostics": diagnostics}


def ablate(steps=300):
    keys = ("equation", "conservation", "symmetry")
    return {
        mode + "-" + "+".join(terms or ["data"]): [
            fit(seed, terms, mode, steps) for seed in (7, 8, 9)
        ]
        for mode in ("fixed", "ramp", "adaptive")
        for terms in ([(), *((key,) for key in keys), keys] if mode == "fixed" else [keys])
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(ablate(), allow_nan=False))
