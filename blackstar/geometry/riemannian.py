"""Local, autonomous mechanics in one regular chart, with one to three coordinates.

Fields are trusted, differentiable PyTorch functions of a single coordinate vector.
This API never accepts a formula, executable model output or untrusted callable.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from .tensors import compatible, real, threshold

Field = Callable[[Tensor], Tensor]


_UNSET = object()


def _coordinates(q, v=_UNSET):
    if not isinstance(q, Tensor) or q.ndim != 1 or not 1 <= q.numel() <= 3:
        raise ValueError("expected one to three local coordinates")
    real(q, (len(q),))
    if v is not _UNSET:
        real(v, q.shape)
        compatible(q, v)


def _jacobian(field, q):
    if torch.is_inference_mode_enabled():
        raise ValueError("configuration derivatives need autograd, use no_grad instead")
    return torch.autograd.functional.jacobian(field, q, create_graph=torch.is_grad_enabled())


def _metric(g, q):
    real(g, (len(q), len(q)))
    compatible(g, q)
    scale = g.detach().abs().max()
    info = torch.finfo(q.dtype)
    if not math.sqrt(info.tiny) <= scale <= math.sqrt(info.max):
        raise ValueError("unsupported metric scale")
    if (g - g.T).detach().abs().max() > scale * threshold(q):
        raise ValueError("metric must be symmetric")
    sym = (g + g.T) / 2
    eigenvalues = torch.linalg.eigvalsh(sym.detach())
    if not torch.isfinite(eigenvalues).all() or eigenvalues[0] <= 0:
        raise ValueError("metric must be positive definite")
    if eigenvalues[0] <= math.sqrt(info.eps) * eigenvalues[-1]:
        raise ValueError("ill-conditioned metric or singular chart")
    return sym


def _raise(g, covector):
    result = torch.linalg.solve(g, covector)
    real(result, covector.shape)
    return result


@dataclass(frozen=True)
class MetricMechanics:
    """L(q,v) = vᵀg(q)v/2 − V(q), local components without a batch axis."""

    metric_field: Field
    potential_field: Field | None = None

    def __post_init__(self):
        if not callable(self.metric_field) or (
            self.potential_field is not None and not callable(self.potential_field)
        ):
            raise ValueError("local field functions required")

    def metric(self, q: Tensor):
        _coordinates(q)
        return _metric(self.metric_field(q), q)

    def potential(self, q: Tensor):
        _coordinates(q)
        value = self.potential_field(q) if self.potential_field is not None else q.new_zeros(())
        real(value, ())
        compatible(q, value)
        return value

    def momentum(self, q: Tensor, v: Tensor):
        _coordinates(q, v)
        p = self.metric(q) @ v
        real(p, q.shape)
        return p

    def velocity(self, q: Tensor, p: Tensor):
        _coordinates(q, p)
        return _raise(self.metric(q), p)

    def lagrangian(self, q: Tensor, v: Tensor):
        value = self.momentum(q, v).dot(v) / 2 - self.potential(q)
        real(value, ())
        return value

    def energy(self, q: Tensor, v: Tensor):
        value = self.momentum(q, v).dot(v) / 2 + self.potential(q)
        real(value, ())
        return value

    def derivative(self, q: Tensor):
        """dg[i,j,k] = ∂_k g_ij, including both off-diagonal entries."""
        _coordinates(q)
        dg = _jacobian(self.metric, q)
        real(dg, (len(q),) * 3)
        return dg

    def christoffel(self, q: Tensor):
        """Second kind Γ[i,j,k], symmetric in j,k. Raise the first index by a solve."""
        g = self.metric(q)
        dg = self.derivative(q)
        lower = (dg + dg.transpose(1, 2) - dg.permute(2, 0, 1)) / 2
        return _raise(g, lower.flatten(1)).reshape_as(lower)

    def acceleration(self, q: Tensor, v: Tensor):
        _coordinates(q, v)
        gamma = self.christoffel(q)
        dV = _jacobian(self.potential, q)
        real(dV, q.shape)
        a = -(gamma @ v) @ v - _raise(self.metric(q), dV)
        real(a, q.shape)
        return a

    def step(self, q: Tensor, v: Tensor, h: float) -> tuple[Tensor, Tensor]:
        """Local RK4 step in (q,v). No symplectic or chart-crossing guarantee."""
        if type(h) not in (float, int) or not math.isfinite(h):
            raise ValueError("finite step required")
        _coordinates(q, v)

        def rhs(state):
            x, u = state.unbind()
            return torch.stack((u, self.acceleration(x, u)))

        z = torch.stack((q, v))
        k1 = rhs(z)
        k2 = rhs(z + h * k1 / 2)
        k3 = rhs(z + h * k2 / 2)
        k4 = rhs(z + h * k3)
        x, u = (z + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)).unbind()
        self.metric(x)
        self.potential(x)
        _coordinates(x, u)
        return x, u
