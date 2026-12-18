"""Thresholded angular divergence and late-window statistics for the double pendulum."""

import torch

from ..benchmarks import initial, integrate
from ..generalization.metrics import stats
from ..guidance.reference import adaptive, tensor_hash


def angular_error(path, reference):
    delta = path[..., :2] - reference[..., :2]
    wrapped = torch.atan2(delta.sin(), delta.cos())
    return wrapped.square().mean(-1).sqrt()


def horizons(error, threshold, dt):
    if threshold <= 0 or dt <= 0 or error.ndim != 2 or not error.isfinite().all():
        raise ValueError("invalid divergence trace")
    above = error > threshold
    first = above.int().argmax(-1)
    escaped = above.any(-1)
    end = error.size(1) - 1
    capped = torch.where(escaped, first, end)
    return {
        "first_crossing": [
            i * dt if crossed else None for i, crossed in zip(first.tolist(), escaped.tolist())
        ],
        "censored": int((~escaped).sum()),
        "capped_mean": float(capped.double().mean()) * dt,
        "cap": dt * end,
        "threshold": threshold,
    }


def summary(z):
    a, b, u, v = z.unbind(-1)
    e = u * u + 0.5 * v * v + u * v * (a - b).cos() - 2 * a.cos() - b.cos()
    late = slice((z.size(1) - 1) // 2, None)
    return {
        "late_cos1": stats(a[:, late].cos().mean(1).tolist()),
        "late_absolute_speed1": stats(u[:, late].abs().mean(1).tolist()),
        "max_energy_drift": (e - e[:, :1]).abs().max().item(),
    }


def study(cfg):
    dt, n = cfg["time_step"], cfg["steps"]
    a = torch.linspace(2.4, 2.8, cfg["count"], dtype=torch.double)
    t = torch.zeros_like(a)[:, None]
    start = initial("double", a)

    def reference(z, tol=5e-14):
        return adaptive("double", t, z, dt, n, tol, tol / 100)

    truth = reference(start)
    second = min(n, round(1 / dt))
    result = {
        "start_angles": a.tolist(),
        "reference_sha256": tensor_hash(truth),
        "DOP853_5e-14": summary(truth),
    }

    def add(name, trajectory):
        err = angular_error(trajectory, truth)
        result[name] = summary(trajectory) | {
            "predictability": horizons(err, cfg["separation_radians"], dt),
            "first_second_angle_rms": err[:, : second + 1].square().mean().sqrt().item(),
            "last_second_angle_rms": err[:, -second - 1 :].square().mean().sqrt().item(),
        }

    for tol in (1e-10, 1e-12):
        add(f"DOP853_{tol}", reference(start, tol))
    offset = start.clone()
    offset[:, 0] += cfg["perturbation"]
    add("perturbed", reference(offset))
    for substeps in (1, 2, 4, 8):
        add(f"rk4_{substeps}", integrate("double", a, n, "rk4", substeps, dt))
    return result
