"""Harmonic phase in normalized canonical pairs Q,P, I=(Q²+P²)/2."""

import math

import torch
from torch import Tensor, nn

from ..geometry.phase import circular
from ..geometry.tensors import compatible, real
from ..mechanics import gradient, smooth_mlp

OBJECTIVES = ("energy", "derivative", "frequency", "context", "short", "multi")


def action(z):
    return z.square().sum(-1, keepdim=True) / 2


def rotate(z, angle):
    """Positive advance of arg(Q − iP), angle [...,1]."""
    q, p = z.chunk(2, -1)
    return angle.cos() * z + angle.sin() * torch.cat((p, -q), -1)


def _check(value, k, d):
    if not isinstance(value, Tensor) or value.ndim < 2 or value.shape[-1] != d:
        raise ValueError("expected a batch of actions or canonical states")
    real(value, tuple(value.shape))
    real(k, (*value.shape[:-1], 1))
    compatible(value, k)
    if (k <= 0).any():
        raise ValueError("harmonic context must be positive")


class HarmonicRate(nn.Module):
    """Identical small scalar networks. Only H-based arms differentiate I f(I,k)."""

    def __init__(self, objective, width=24):
        super().__init__()
        if objective not in OBJECTIVES:
            raise ValueError("unknown frequency objective")
        self.objective = objective
        self.net = smooth_mlp(2, 1, width)

    @property
    def has_energy(self):
        return self.objective not in ("frequency", "context")

    def hamiltonian(self, i, k):
        if not self.has_energy:
            raise ValueError("no explicit learned energy")
        _check(i, k, 1)
        if (i < 0).any():
            raise ValueError("nonnegative action required")
        return i * self.net(torch.cat([i, k], -1))

    def rate(self, i: Tensor, k: Tensor) -> Tensor:
        _check(i, k, 1)
        if (i < 0).any():
            raise ValueError("nonnegative action required")
        if self.has_energy:
            if torch.is_inference_mode_enabled():
                raise ValueError("Hamiltonian rates require a gradient tape")
            return gradient(lambda j: self.hamiltonian(j, k), i)
        if self.objective == "context":
            i = torch.zeros_like(i)
        return self.net(torch.cat([i, k], -1))

    def forward(self, z: Tensor, k: Tensor, h: float):
        _check(z, k, 2)
        if type(h) not in (float, int) or not math.isfinite(h):
            raise ValueError("finite step required")
        return rotate(z, self.rate(action(z), k) * h)

    def loss(self, start, k, energy, omega, times, states):
        """One network call per start even when scoring several supplied phase horizons."""
        i = action(start)
        if self.objective == "energy":
            return (self.hamiltonian(i, k) - energy).square().mean()
        rate = self.rate(i, k)
        if self.objective in ("derivative", "frequency", "context"):
            return (rate - omega).square().mean()
        n = 1 if self.objective == "short" else times.numel()
        pred = rotate(start[:, None], rate[:, None] * times[None, :n, None])
        _, _, error, valid = circular(pred, states[:, :n])
        if not valid.all():
            raise ValueError("training requires a resolved phase")
        return error.mean()
