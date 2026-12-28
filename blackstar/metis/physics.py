"""Dimensionless unit-mass clocks. Only the grader receives future samples and coefficients."""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.integrate import solve_ivp

from ..autonomy.fields import Episode, Field, library
from ..autonomy.identification import from_history
from ..autonomy.laws_data import clock_force
from ..generalization.partition import sha
from ..operators import rk4

ACTIONS = ("sparse", "linear", "ridge", "full", "basis", "direct")
DT = 0.15
STEP = 0.05
HORIZON = 40
PLAN = {
    "models": {"clock": ["basis", "direct"]},
    "codes": 12,
    "width": 32,
    "clock": {"window": 9},
}
LIMITS = {"state": 0.12, "force": 0.18, "phase": 0.20, "balance": 0.15}


@dataclass(frozen=True)
class History:
    samples: tuple[tuple[float, float, float], ...]

    def __post_init__(self):
        h = np.array(self.samples)
        if (
            h.shape not in ((4, 3), (6, 3), (9, 3))
            or not np.isfinite(h).all()
            or np.max(abs(h)) > 10
        ):
            raise ValueError("expected bounded (q,v,F) observations")

    def padded(self):
        return self.samples + (self.samples[-1],) * (9 - len(self.samples))


@dataclass(frozen=True)
class Reference:
    theta: tuple[float, ...]
    trajectory: np.ndarray
    forces: np.ndarray
    # One *later* window is available exclusively for optional auxiliary training.
    future: History


def episode(rng, family, n, noise):
    q0, v0 = rng.uniform(0.55, 1.35), rng.uniform(-0.55, 0.55)
    k = rng.uniform(0.75, 1.55)
    amplitudes = [
        rng.uniform(0.12, 0.4),
        rng.uniform(0.09, 0.36),
        rng.uniform(0.12, 0.42),
        rng.uniform(0.05, 0.17),
        rng.uniform(0.5, 1.1),
    ]
    theta = (k, *(float(a) if i == family else 0.0 for i, a in enumerate(amplitudes, 1)))
    params = np.array([theta])

    def rhs(t, z):
        return z[1], clock_force(*z, t, params)[0]

    start = (n - 1) * DT
    times = np.r_[np.arange(n) * DT, start + STEP * np.arange(1, HORIZON + 1)]
    sol = solve_ivp(
        rhs, (0, times[-1]), (q0, v0), method="DOP853", t_eval=times, rtol=1e-11, atol=1e-13
    )
    if not sol.success:
        raise ArithmeticError(sol.message)
    q, v = sol.y
    f = clock_force(q, v, times, params)
    observed = f[: n + 1].copy()
    observed[:n] += rng.normal(0, noise, n)
    samples = tuple(zip(q.tolist(), v.tolist(), observed.tolist()))
    # Append the true force at one further acquisition interval, training only.
    future = History((*samples[1:n], (float(q[n + 2]), float(v[n + 2]), float(f[n + 2]))))
    return History(samples[:n]), Reference(theta, sol.y[:, n:].T, f[n:], future)


def bank(counts, auxiliary):
    result = {}
    seen = set()
    for index, (split, n) in enumerate([("specialist", auxiliary), *counts.items()]):
        rng = np.random.default_rng(802100 + index)
        rows = []
        for i in range(n):
            family = (4 + i % 2) if split == "confirmation" else i % 4
            count = int(rng.choice([4, 6, 9]))
            noise = float(rng.choice([0, 0.02, 0.08, 0.18]))
            h, ref = episode(rng, family, count, noise)
            key = sha(h.samples[0][:2])
            if key in seen:
                raise ValueError("repeated initial state")
            seen.add(key)
            rows.append((h, ref, {"group": key, "family": family, "noise": noise}))
        result[split] = rows
    return result, result.pop("specialist")


def specialists(lessons, steps):
    history = torch.tensor([h.padded() for h, _, _ in lessons], dtype=torch.float32)
    probes = np.random.default_rng(802200).uniform(
        [-1.6, -1.8, 0], [1.6, 1.8, 3.3], (len(lessons), 16, 3)
    )
    y = np.stack(
        [
            clock_force(*p.T, np.array([ref.theta]))
            for p, (_, ref, _) in zip(probes, lessons, strict=True)
        ]
    )
    data = Episode(history, torch.tensor(probes, dtype=torch.float32))
    targets = torch.tensor(y, dtype=torch.float32)
    models = {}
    for name in ("basis", "direct"):
        torch.manual_seed(802201)
        model = Field(PLAN, "clock", name)
        opt = torch.optim.Adam(model.parameters(), lr=0.004)
        rng = np.random.default_rng(802202)
        for _ in range(steps):
            idx = rng.integers(len(history), size=32)
            opt.zero_grad()
            (model(data.subset(idx)) - targets[idx]).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
            opt.step()
        models[name] = model.eval().double()
    return models


def estimate(h: History, action: str, models: dict):
    if action not in ACTIONS:
        raise ValueError("unknown field")
    data = Episode(torch.tensor([h.padded()], dtype=torch.float64), torch.empty(1, 0, 3))
    n = len(h.samples)
    if action in ("basis", "direct"):
        model = models[action]
        z = model.encode(data)
        if action == "direct":
            return lambda x: model.force(z, x[None])[0]
        coeff = model.coefficients(z)[0]
    elif action == "sparse":
        coeff = from_history(data, n, DT).coefficients[0]
    else:
        hist = data.history[0, :n]
        design = library(
            torch.column_stack((hist[:, :2], torch.arange(n, dtype=hist.dtype) * DT))
        )
        y = hist[:, 2]
        if action == "linear":
            coeff = hist.new_zeros(4)
            coeff[0] = (torch.linalg.pinv(design[:, :1]) @ y)[0]
        elif action == "ridge":
            prior = hist.new_tensor([1.0, 0.0, 0.0, 0.0])
            coeff = prior + torch.linalg.solve(
                design.T @ design + 0.1 * torch.eye(4, dtype=hist.dtype),
                design.T @ (y - design @ prior),
            )
        else:
            coeff = torch.linalg.pinv(design, rtol=1e-8, atol=1e-10) @ y
    return lambda x: library(x) @ coeff


def diagnostics(path, force, ref):
    k, b, g, d, c, s = ref.theta
    q, v, t = path.T
    energy = (
        0.5 * (v * v + k * q * q) + b * q**4 / 4 + c * q**6 / 6 + s * (1 - np.exp(-q * q / 2))
    )
    power = v * (d * np.cos(1.75 * t) - g * v)
    work = np.cumsum(0.5 * STEP * (power[:-1] + power[1:]))
    pred = path[1:, :2]
    a = np.arctan2(-pred[:, 1], pred[:, 0])
    r = np.arctan2(-ref.trajectory[:, 1], ref.trajectory[:, 0])

    def relative(y, y0):
        return float(np.linalg.norm(y - y0) / max(np.linalg.norm(y0), 1e-9))

    return {
        "state": relative(pred, ref.trajectory),
        "force": relative(force, ref.forces),
        "phase": float(abs(np.angle(np.exp(1j * (a - r)))).max()),
        "balance": float(np.max(abs(energy[1:] - energy[0] - work)) / max(energy[0], 1e-9)),
    }


@torch.no_grad()
def execute(h: History, action: str, models: dict, ref: Reference):
    f = estimate(h, action, models)
    z = torch.tensor([*h.samples[-1][:2], DT * (len(h.samples) - 1)], dtype=torch.float64)
    path = [z]

    def rhs(x):
        return torch.stack((x[1], f(x[None])[0], torch.ones_like(x[2])))

    for _ in range(HORIZON):
        z = rk4(rhs, z, STEP)
        if not torch.isfinite(z).all() or z[:2].abs().max() > 10:
            break
        path.append(z)
    stable = len(path) == HORIZON + 1
    metrics = {}
    if stable:
        values = torch.stack(path)
        # Query only the frozen field at withheld states, after rollout.
        probes = torch.column_stack((torch.from_numpy(ref.trajectory), values[1:, 2]))
        metrics = diagnostics(values.numpy(), f(probes).numpy(), ref)
    reasons = [k for k, v in LIMITS.items() if not metrics.get(k, float("inf")) <= v]
    return {
        "success": not reasons,
        "verification": "numerical" if not reasons else "rejected",
        "reason": ("unstable" if not stable else ",".join(reasons) or "accepted"),
        "completed": stable,
        "stable": stable,
        "metrics": metrics,
        "expansions": 0,
        "calls": 1,
        "candidates": 1,
        "steps": min(len(path), HORIZON),
    }
