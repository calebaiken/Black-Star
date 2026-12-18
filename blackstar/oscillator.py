"""Dimensionless, unit-frequency harmonic oscillator. State order is (q,p)."""

import torch
from torch import Tensor


def trajectories(amplitude: Tensor, phase: Tensor, steps: int, dt: float) -> Tensor:
    if amplitude.ndim != 1 or amplitude.shape != phase.shape:
        raise ValueError("amplitude and phase must be matching vectors")
    time = torch.arange(steps, device=phase.device, dtype=phase.dtype) * dt
    angle = time + phase[:, None]
    return amplitude[:, None, None] * torch.stack((angle.cos(), -angle.sin()), dim=-1)


def energy(state: Tensor) -> Tensor:
    return 0.5 * state.square().sum(-1)


def midpoint_residual(start: Tensor, end: Tensor, dt: float) -> Tensor:
    """Implicit midpoint defect in state units. Exact continuous samples have O(dt^3) defect."""
    if dt <= 0 or start.shape != end.shape or start.size(-1) != 2:
        raise ValueError("expected matching (q,p) states and positive dt")
    q, p = ((start + end) / 2).unbind(-1)
    return end - start - dt * torch.stack((p, -q), dim=-1)
