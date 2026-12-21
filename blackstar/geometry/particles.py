"""Euclidean particle batches in free space, canonical (positions, momenta)."""

from dataclasses import dataclass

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


def graph_inputs(q: Tensor, edges: Tensor | None) -> Tensor:
    if not isinstance(q, Tensor) or q.ndim != 3:
        raise ValueError("expected particle positions [batch,n,d]")
    b, n, d = q.shape
    if b < 1 or not 2 <= n <= 8 or d not in (2, 3):
        raise ValueError("support requires 2..8 particles in dimension 2 or 3")
    real(q, (b, n, d))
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
        real(self.p, tuple(self.q.shape))
        real(self.mass, (*self.q.shape[:2], 1))
        compatible(self.q, self.p)
        compatible(self.q, self.mass)
        if (self.mass <= 0).any():
            raise ValueError("mass must be positive")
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

    def force(self, model) -> Tensor:
        force = model(self.q, self.edges)
        real(force, tuple(self.q.shape))
        compatible(force, self.q)
        return force if self.source is None else force + self.source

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
    delta, r2 = separation(q)
    a = complete(q) if edges is None else edges
    return (a.unsqueeze(-1) * (0.4 + 0.1 * r2) * delta).sum(2)


def spring_energy(q: Tensor, edges: Tensor | None = None) -> Tensor:
    """Each undirected edge counted once."""
    r2 = separation(q)[1].squeeze(-1)
    a = complete(q) if edges is None else edges
    return (a * (0.2 * r2 + 0.025 * r2.square())).sum((1, 2)) / 2


def kick_drift_kick(
    force, q: Tensor, p: Tensor, mass: Tensor, h: float
) -> tuple[Tensor, Tensor]:
    """Canonical unit of time h. Use the same force function for both half-kicks."""
    half = p + (h / 2) * force(q)
    next_q = q + h * half / mass
    return next_q, half + (h / 2) * force(next_q)


def angular(q: Tensor, p: Tensor) -> Tensor:
    """Planar angular momentum about the fixed origin, last two axes (nodes, xy)."""
    if q.shape != p.shape or q.ndim < 2 or q.size(-1) != 2:
        raise ValueError("expected matching planar positions and momenta")
    return (q[..., 0] * p[..., 1] - q[..., 1] * p[..., 0]).sum(-1)
