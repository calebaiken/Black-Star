"""Validate true state, energy and angular momentum independently of learned objectives."""

import hashlib
import math
from statistics import mean

import torch

from .mechanics import OPEN, balance, classical, evaluation_starts
from .objectives import defects


def tensor_hash(*values):
    digest = hashlib.sha256()
    for x in values:
        digest.update(str((tuple(x.shape), x.dtype)).encode())
        digest.update(x.detach().contiguous().cpu().numpy().tobytes())
    return digest.hexdigest()


def independent_rhs(name):
    """Independent NumPy implementations. Angles in radians and unit masses."""
    import numpy as np

    def rhs(t, y):
        if name == "double":
            q, r, u, v = y
            # Solve M a = Q instead of eliminating one acceleration by hand.
            c = np.cos(q - r)
            b = [-2 * np.sin(q) - v * v * np.sin(q - r), -np.sin(r) + u * u * np.sin(q - r)]
            return [u, v, *np.linalg.solve([[2, c], [c, 1]], b)]
        if name == "gravity":
            return [*y[2:], *(-y[:2] / np.linalg.norm(y[:2]) ** 3)]
        q, v = y
        return [
            v,
            {
                "harmonic": -q,
                "driven": 0.3 * np.cos(2 * t) - q,
                "damped": -q - v / 5,
                "duffing": -q * (1 + q * q),
                "pendulum": -np.sin(q),
            }[name],
        ]

    return rhs


def adaptive(system, time, z, h, steps, rtol, atol):
    """A second RHS in NumPy and adaptive DOP853. Imports stay out of inference."""
    import numpy as np
    from scipy.integrate import solve_ivp

    right = independent_rhs(system)
    result = []
    for t, start in zip(time.flatten().tolist(), z.double().numpy()):
        times = np.linspace(t, t + h * steps, steps + 1)
        sol = solve_ivp(
            right, (t, times[-1]), start, t_eval=times, method="DOP853", rtol=rtol, atol=atol
        )
        if not sol.success or len(sol.t) != steps + 1 or not np.isfinite(sol.y).all():
            raise ArithmeticError("reference integration failed")
        result.append(sol.y.T)
    return torch.from_numpy(np.stack(result))


@torch.no_grad()
def rollout(step, t, z, h, steps):
    states = [z]
    for i in range(steps):
        z = step(t + i * h, z, h)
        states.append(z)
    return torch.stack(states, 1)


def diagnostics(system, t, states, truth, h, horizons, model=None):
    """Cumulative state RMSE excludes the given initial state. Evaluate true energy."""
    states = states.double()
    times = (
        t.double()[:, None, :]
        + torch.arange(states.size(1) - 1, dtype=torch.double)[None, :, None] * h
    )
    increments = balance(system, times, states[:, :-1], states[:, 1:], h)
    series = {"physical_balance_mae": increments.cumsum(1).abs()}
    if system == "gravity":
        q, v = states.chunk(2, -1)
        ell = q[..., 0] * v[..., 1] - q[..., 1] * v[..., 0]
        series["angular_momentum_mae"] = (ell[:, 1:] - ell[:, :1]).abs()
    if model is not None and model.method == "hamiltonian" and system not in OPEN:
        with torch.no_grad():
            latent = model.net.energy(states.to(next(model.parameters()))).squeeze(-1).double()
        series["learned_H_mae"] = (latent[:, 1:] - latent[:, :1]).abs()
    output = {}
    for length in horizons:
        error = (states[:, 1 : length + 1] - truth[:, 1 : length + 1]).square().mean().sqrt()
        metrics = {
            "rmse": error.item(),
            **{k: x[:, :length].mean().item() for k, x in series.items()},
        }
        output[str(length)] = {
            key: value if math.isfinite(value) else None for key, value in metrics.items()
        }
    return output


def references(system, h, evaluation):
    horizons = evaluation["horizons"]
    steps = max(horizons)
    data = {}
    records = {}
    for split, (t, z) in evaluation_starts(system, evaluation["phases"]).items():
        truth, coarser = [
            adaptive(
                system, t, z, h, steps, factor * evaluation["rtol"], factor * evaluation["atol"]
            )
            for factor in (1, 100)
        ]
        change = (truth - coarser).abs().max().item()
        if change > 1e-6:
            raise ValueError(f"reference tolerances not converged on {system} {split}")
        results = {"DOP853": diagnostics(system, t, truth, truth, h, horizons)}
        for method in ("euler", "rk4", "verlet"):

            def step(time, state, dt, method=method):
                return classical(system, method, time, state, dt)

            path = rollout(step, t, z, h, steps)
            results[method] = diagnostics(system, t, path, truth, h, horizons)
        data[split] = (t, z, truth)
        records[split] = {
            "sha256": tensor_hash(t, z, truth),
            "tightening_max": change,
            "controls": results,
        }
    return data, records


def training_checks(system, samples, h):
    t, x, y = samples
    # Independent check at up to 32 fixed positions across the entire training stream.
    indices = torch.linspace(0, t.numel() - 1, min(32, t.numel())).long()
    times, starts, targets = (v.flatten(0, 1)[indices] for v in samples)
    truth = adaptive(system, times, starts, h, 1, 1e-12, 1e-14)[:, 1]
    error = (targets.double() - truth).abs().max().item()
    if error > 1e-6:
        raise ArithmeticError("one-step labels inconsistent with independent reference")
    eq, work = defects(system, t.double(), x.double(), y.double(), h)
    return {
        "sha256": tensor_hash(t, x, y),
        "label_max": error,
        "checked": len(indices),
        "midpoint_rms_on_labels": eq.square().mean().sqrt().item(),
        "balance_rms_on_labels": work.square().mean().sqrt().item(),
    }


def angle_summary(history):
    result = {}
    for key in history[0]["cosine"]:
        summary = {}
        for name, part in (
            ("first100", history[:100]),
            ("last100", history[-100:]),
            ("all", history),
        ):
            vals = [row["cosine"][key] for row in part if row["cosine"][key] is not None]
            summary[name] = {
                "mean": mean(vals) if vals else None,
                "negative": mean(int(v < 0) for v in vals) if vals else None,
                "undefined": len(part) - len(vals),
            }
        result[key] = summary
    return result
