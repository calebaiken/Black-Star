"""Euclidean particle batches in free space, canonical (positions, momenta)."""

import math
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from ..sentinel_v3.physical import balance
from ..sentinel_v3.types import Outcome, Report
from .actions import Euclidean
from .tensors import compatible, real


def complete(q: Tensor) -> Tensor:
    b, n, _ = q.shape
    a = 1 - torch.eye(n, dtype=q.dtype, device=q.device)
    return a.expand(b, n, n)


def _positions(q: Tensor) -> None:
    if not isinstance(q, Tensor) or q.ndim != 3:
        raise ValueError("expected particle positions [batch,n,d]")
    b, n, d = q.shape
    if b < 1 or not 2 <= n <= 8 or d not in (2, 3):
        raise ValueError("support requires 2..8 particles in dimension 2 or 3")
    real(q, (b, n, d))


def _momenta(q: Tensor, p: Tensor, mass: Tensor) -> None:
    real(p, tuple(q.shape))
    real(mass, (*q.shape[:2], 1))
    compatible(q, p)
    compatible(q, mass)
    if (mass <= 0).any():
        raise ValueError("mass must be positive")


def graph_inputs(q: Tensor, edges: Tensor | None) -> Tensor:
    _positions(q)
    b, n, _ = q.shape
    if edges is None:
        return complete(q)
    real(edges, (b, n, n))
    compatible(q, edges)
    if (
        (edges < 0).any()
        or not torch.equal(edges, edges.mT)
        or edges.diagonal(dim1=1, dim2=2).any()
    ):
        raise ValueError("edges must be undirected, nonnegative, with zero diagonal")
    return edges


def permutation(order: Tensor, n: int, device: torch.device):
    if (
        not isinstance(order, Tensor)
        or order.dtype != torch.long
        or order.shape != (n,)
        or order.device != device
        or not torch.equal(order.sort().values, torch.arange(n, device=device))
    ):
        raise ValueError("expected a permutation of all nodes")


@dataclass(frozen=True)
class Particles:
    """One fixed edge weight per pair and an optional constant external force per node."""

    q: Tensor
    p: Tensor
    mass: Tensor
    edges: Tensor
    source: Tensor | None = None
    boundary: str = "free"

    def __post_init__(self):
        if self.boundary != "free" or self.edges is None:
            raise ValueError("explicit graph in free space required")
        graph_inputs(self.q, self.edges)
        _momenta(self.q, self.p, self.mass)
        if self.source is not None:
            real(self.source, tuple(self.q.shape))
            compatible(self.q, self.source)

    def transform(self, motion: Euclidean, order: Tensor) -> "Particles":
        """The same relabeling acts on both ends of each edge. Free space is invariant."""
        permutation(order, self.q.size(1), self.q.device)
        return Particles(
            motion.points(self.q[:, order]),
            motion.vectors(self.p[:, order]),
            self.mass[:, order],
            self.edges[:, order][:, :, order],
            None if self.source is None else motion.vectors(self.source[:, order]),
            self.boundary,
        )

    def _force_at(self, model, q: Tensor) -> Tensor:
        force = model(q, self.edges)
        real(force, tuple(q.shape))
        compatible(force, q)
        return force if self.source is None else force + self.source

    def force(self, model) -> Tensor:
        return self._force_at(model, self.q)

    def advance(self, model, h: float) -> "Particles":
        """Advance a weighted free graph with the same sources and edges at both kicks."""
        q, p = kick_drift_kick(lambda x: self._force_at(model, x), self.q, self.p, self.mass, h)
        return replace(self, q=q, p=p)

    def require_study(self):
        """The registered packed benchmark assumes isolated, complete, planar graphs."""
        if (
            self.q.shape[-1] != 2
            or self.source is not None
            or self.boundary != "free"
            or not torch.equal(self.edges, complete(self.q))
        ):
            raise ValueError("study requires an isolated planar unit complete graph")

    def isolated_claim(self, law: str, history: list, tolerance: float = 1e-10) -> Report:
        """Scope a numerical claim for the registered isolated particle systems."""
        if law not in ("momentum", "angular_momentum", "energy"):
            return Report(Outcome.UNSUPPORTED, "particles", "unknown exchange law")
        if self.source is not None and self.source.ne(0).any():
            return Report(
                Outcome.ASSUMPTION_DEPENDENT,
                "particles",
                "external source present",
                obligations=("account for work, impulse or torque about the declared origin",),
            )
        return balance(law, history, "isolated", tolerance=tolerance)


def separation(q: Tensor) -> tuple[Tensor, Tensor]:
    delta = q[:, None, :, :] - q[:, :, None, :]
    return delta, delta.square().sum(-1, keepdim=True)


def spring_force(q: Tensor, edges: Tensor | None = None) -> Tensor:
    """Reference only. Each edge contributes U = 0.2 r² + 0.025 r⁴."""
    a = graph_inputs(q, edges)
    delta, r2 = separation(q)
    return (a.unsqueeze(-1) * (0.4 + 0.1 * r2) * delta).sum(2)


def spring_energy(q: Tensor, edges: Tensor | None = None) -> Tensor:
    """Each undirected edge counted once."""
    a = graph_inputs(q, edges)
    r2 = separation(q)[1].squeeze(-1)
    return (a * (0.2 * r2 + 0.025 * r2.square())).sum((1, 2)) / 2


def kick_drift_kick(
    force, q: Tensor, p: Tensor, mass: Tensor, h: float
) -> tuple[Tensor, Tensor]:
    """Canonical unit of time h. Use the same force function for both half-kicks."""
    if type(h) not in (float, int) or not math.isfinite(h):
        raise ValueError("expected a finite time step")
    _positions(q)
    _momenta(q, p, mass)

    def kick(x):
        value = force(x)
        real(value, tuple(q.shape))
        compatible(q, value)
        return (h / 2) * value

    half = p + kick(q)
    next_q = q + h * half / mass
    real(next_q, tuple(q.shape))
    next_p = half + kick(next_q)
    real(next_p, tuple(p.shape))
    return next_q, next_p


def angular(q: Tensor, p: Tensor) -> Tensor:
    """Planar angular momentum about the fixed origin, last two axes (nodes, xy)."""
    if q.shape != p.shape or q.ndim < 2 or q.size(-1) != 2:
        raise ValueError("expected matching planar positions and momenta")
    return (q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]).sum(-1)
