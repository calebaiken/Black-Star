"""All-step gradient diagnostics and explicitly controlled feedback."""

import itertools

import torch

from .mechanics import balance, rhs, scales
from .models import LOSS_METHODS

COMPONENTS = ("data", "equation", "balance")
PAIRS = tuple(itertools.combinations(COMPONENTS, 2))


def defects(system, t, z, pred, h):
    return pred - z - h * rhs(system, t + h / 2, (z + pred) / 2), balance(system, t, z, pred, h)


def losses(system, t, z, pred, target, h, scaled=False):
    defect, work = defects(system, t, z, pred, h)
    if scaled:
        state_scale, energy_scale = scales(system, z)
        defect, work = defect / state_scale, work / energy_scale
    return {k: v.square().mean() for k, v in zip(COMPONENTS, (pred - target, defect, work))}


def gradients(errors, params):
    params = tuple(params)
    result = {}
    for key, loss in errors.items():
        parts = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
        result[key] = torch.cat(
            [
                (g if g is not None else torch.zeros_like(p)).flatten()
                for p, g in zip(params, parts)
            ]
        )
    return result


def cosine(left, right):
    scale = left.norm() * right.norm()
    if not scale:
        return None
    return float((left @ right / scale).clamp(-1, 1))


def active(method):
    if method == "data" or method not in LOSS_METHODS:
        return ()
    if method in ("equation", "balance"):
        return (method,)
    return ("equation", "balance")


def correction(data, auxiliary):
    """Add this multiple of data to the auxiliary gradient to remove opposition."""
    return float((-(data @ auxiliary) / data.square().sum().clamp_min(1e-30)).clamp_min(0))


class Objective:
    def __init__(self, method, weight):
        self.method = method
        self.weight = weight
        self.average = {}

    def __call__(self, errors, params):
        g = gradients(errors, params)
        norms = {k: float(v.norm()) for k, v in g.items()}
        mse = {k: float(v.detach()) for k, v in errors.items()}
        angles = {f"{a}_{b}": cosine(g[a], g[b]) for a, b in PAIRS}
        weights = {k: 0.0 for k in COMPONENTS}
        weights["data"] = 1.0
        for k in COMPONENTS:
            self.average[k] = 0.95 * self.average.get(k, mse[k]) + 0.05 * mse[k]
        for k in active(self.method):
            ratio = 1.0
            if self.method in ("adaptive", "grad_balance"):
                values = self.average if self.method == "adaptive" else norms
                ratio = max(0.05, min(20.0, values["data"] / (values[k] + 1e-12)))
            weights[k] = self.weight * ratio
            if self.method == "projection":
                weights["data"] += self.weight * correction(g["data"], g[k])
        total = weights["data"] * errors["data"]
        for k in active(self.method):
            total = total + weights[k] * errors[k]
        return total, {"mse": mse, "norm": norms, "cosine": angles, "effective_weight": weights}
