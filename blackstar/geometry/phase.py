"""Dimensionless phase and radius for trajectories in (q,v), with theta=arg(q-i v)."""

import math

import torch
from torch import Tensor

from .tensors import compatible, real

MIN_RADIUS = 1e-6


def circular(estimate: Tensor, target: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return radii, unit-chord squared and joint validity, with finite derivatives at zero."""
    if estimate.ndim < 2 or estimate.shape[-1] != 2:
        raise ValueError("expected [...,q v] pairs")
    real(estimate, tuple(estimate.shape))
    real(target, tuple(estimate.shape))
    compatible(estimate, target)
    r, s = estimate.norm(dim=-1), target.norm(dim=-1)
    valid = (r > MIN_RADIUS) & (s > MIN_RADIUS)
    u = estimate / r.clamp_min(MIN_RADIUS).unsqueeze(-1)
    v = target / s.clamp_min(MIN_RADIUS).unsqueeze(-1)
    chord = (u - v).square().sum(-1)
    return r, s, torch.where(valid, chord, 0.0), valid


def phase_loss(estimate: Tensor, target: Tensor) -> Tensor:
    """Auxiliary radial + circular errors in units q*=v*=1. Zero targets have no angle."""
    r, s, chord, valid = circular(estimate, target)
    return (r - s).square().mean() + chord.sum() / valid.sum().clamp_min(1)


def increments(path: Tensor) -> tuple[Tensor, Tensor]:
    """Principal successive advances. Reject unresolved or undersampled paths."""
    q, v = path.unbind(-1)
    cross = v[:, :-1] * q[:, 1:] - q[:, :-1] * v[:, 1:]
    dot = (path[:, :-1] * path[:, 1:]).sum(-1)
    angle = torch.atan2(cross, dot)
    valid = (path.norm(dim=-1) > MIN_RADIUS).all(-1) & (angle.abs() < math.pi / 2).all(-1)
    return angle.sum(-1), valid


def diagnostics(states: Tensor, truth: Tensor, h: float) -> dict[str, Tensor]:
    """Per-path errors. Initial samples are used for unwrapping but excluded from means.

    angular_mse is the angular *contribution* to state MSE, as in guidance.phase.parts.
    circular_mse is the mean squared chord on S¹. An unavailable predicted angle costs
    the worst chord squared (4) when the target has a direction.
    """
    if states.ndim != 3 or states.shape[1] < 2 or not math.isfinite(h) or h <= 0:
        raise ValueError("expected [B,T+1,2] and a positive time step")
    r, s, chord, valid = circular(states, truth)
    estimate, ok_p = increments(states)
    reference, ok_y = increments(truth)
    ok = ok_p & ok_y
    drift = estimate - reference
    a, b = states[:, 1:], truth[:, 1:]
    r, s, chord, valid = (v[:, 1:] for v in (r, s, chord, valid))
    target_ok = s > MIN_RADIUS
    available = target_ok.sum(-1)
    penalized = torch.where(target_ok & ~valid, 4.0, chord)

    # Unlike unit directions, the weighted angular term has a continuous extension to 0.
    def unit(x, length):
        return x / torch.where(length > 0, length, 1.0).unsqueeze(-1)

    angular = (unit(a, r) - unit(b, s)).square().sum(-1) * r * s / 2
    return {
        "radial_mse": (r - s).square().mean(-1) / 2,
        "angular_mse": angular.mean(-1),
        "circular_mse": torch.where(
            available > 0, penalized.sum(-1) / available.clamp_min(1), torch.nan
        ),
        "phase_coverage": valid.double().mean(-1),
        "winding_resolved": ok.double(),
        "phase_drift": torch.where(ok, drift, torch.nan),
        "absolute_drift": torch.where(ok, drift.abs(), torch.nan),
        "frequency_error": torch.where(ok, drift.abs() / (h * (states.size(1) - 1)), torch.nan),
    }
