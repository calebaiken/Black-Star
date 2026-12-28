"""One-dimensional unit-mass Hamiltonians. Bounds concern the continuous ODE only."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..architectures import SymplecticStep
from ..geometry.tensors import real
from ..mechanics import gradient

FAMILIES = ("bounded", "augmented", "tail", "polynomial", "hybrid")


class PositivePolynomial(nn.Module):
    """V=(a/2)q²+(b/4)q⁴ with a,b strictly above a fixed positive floor in real arithmetic."""

    def __init__(self):
        super().__init__()
        self.raw = nn.Parameter(torch.zeros(2))

    @property
    def coefficients(self):
        return F.softplus(self.raw) + 0.02

    def forward(self, q: Tensor) -> Tensor:
        a, b = self.coefficients
        s = q.square()
        return (a / 2 + b * s / 4) * s


class Background(nn.Module):
    """Attach a specified tail or a learned correction to an unmodified tanh network."""

    def __init__(self, kind: str, net: nn.Sequential):
        super().__init__()
        if kind not in ("tail", "hybrid", "augmented"):
            raise ValueError("unknown background")
        self.kind = kind
        self.net = net
        if kind == "hybrid":
            self.polynomial = PositivePolynomial()
        if kind == "augmented":
            self.weights = nn.Parameter(torch.zeros(2))

    def forward(self, q):
        correction = self.net(q)
        if self.kind == "tail":
            return q.pow(4) / 4 + correction
        if self.kind == "hybrid":
            return self.polynomial(q) + correction
        # Two bounded features match the parameter count of the hybrid.
        u = q.tanh()
        return self.weights[0] * u + self.weights[1] * u.square() + correction


class PotentialMap(SymplecticStep):
    """Canonical [q,p] kick–drift–kick. Coercivity is a property of V, independent of h."""

    def __init__(self, kind, width=24):
        if kind not in FAMILIES:
            raise ValueError("unknown potential")
        super().__init__(1, width)
        self.kind = kind
        if kind == "polynomial":
            self.potential = PositivePolynomial()
        elif kind != "bounded":
            self.potential = Background(kind, self.potential)

    def forward(self, z, dt):
        if not isinstance(z, Tensor) or z.ndim != 2 or z.shape[-1] != 2:
            raise ValueError("expected [batch,2] canonical pairs")
        real(z, tuple(z.shape))
        if type(dt) not in (int, float) or not math.isfinite(dt):
            raise ValueError("finite step required")
        if torch.is_inference_mode_enabled():
            raise ValueError("use ordinary autograd or no_grad for potential gradients")
        return super().forward(z, dt)

    def force(self, q):
        if not isinstance(q, Tensor) or q.ndim != 2 or q.shape[-1] != 1:
            raise ValueError("expected [batch,1] positions")
        real(q, tuple(q.shape))
        if torch.is_inference_mode_enabled():
            raise ValueError("use ordinary autograd or no_grad for potential gradients")
        return -gradient(self.potential, q)

    def energy(self, state):
        q, p = state.split(1, -1)
        return self.potential(q).squeeze(-1) + 0.5 * p.square().squeeze(-1)

    def envelope(self):
        """Return b,C in V >= b q⁴/4 - C. None means no positive quartic guarantee."""
        if self.kind in ("bounded", "augmented"):
            return None
        if self.kind == "polynomial":
            b = self.potential.coefficients[1]
            return b, b.new_zeros(())
        c = self.potential.net[-1].weight.abs().sum()
        b = (
            self.potential.polynomial.coefficients[1]
            if self.kind == "hybrid"
            else c.new_ones(())
        )
        return b, c

    def confinement_scale(self, start: Tensor):
        """FP estimate of the continuous position bound. No interval rounding claim."""
        if not isinstance(start, Tensor) or start.ndim != 2 or start.size(-1) != 2:
            raise ValueError("expected a batch of canonical pairs")
        real(start, tuple(start.shape))
        if any(not v.isfinite().all() for v in self.parameters()):
            raise ValueError("finite weights required")
        bound = self.envelope()
        if bound is None:
            return None
        b, c = bound
        fourth = 4 * (self.energy(start) + c) / b
        if not torch.isfinite(fourth).all() or (fourth < 0).any():
            raise ArithmeticError("unresolved energy bound")
        return fourth.sqrt().sqrt()


def duffing_potential(q):
    return q.square() / 2 + q.pow(4) / 4


def duffing_force(q):
    return -q * (1 + q.square())
