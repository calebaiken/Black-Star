"""NOETHER graphs conditioned on a scalar interaction parameter, with fixed edge weights."""

import torch
from torch import Tensor, nn

from ..architectures import MessageGraph
from ..geometry.particles import graph_inputs, separation
from ..geometry.tensors import compatible, real
from ..mechanics import gradient, smooth_mlp

GRAPHS = ("message", "directed", "symmetric", "potential")


def _context(q, edges, alpha):
    a = graph_inputs(q, edges)
    real(alpha, (q.shape[0], 1))
    compatible(q, alpha)
    if q.size(-1) != 2 or (alpha <= 0).any():
        raise ValueError("planar positions and a positive context are required")
    return a


class Interaction(nn.Module):
    """All four registered models have 1,010 parameters. Mass enters the integrator only."""

    def __init__(self, method: str):
        super().__init__()
        if method not in GRAPHS:
            raise ValueError("unknown graph head")
        self.method = method
        if method == "message":
            self.graph = MessageGraph(3, width=14, outputs=2)
        else:
            self.embedding = smooth_mlp(2, 2, width=19)
            self.readout = smooth_mlp(2 + 2 * 2, 1, width=19)

    def _messages(self, q, edges, alpha):
        b, n, _ = q.shape
        delta, s = separation(q)
        inputs = torch.cat([s / 4, alpha[:, None, None].expand(b, n, n, 1)], -1)
        a = edges.unsqueeze(-1)
        local = (a * self.embedding(inputs)).sum(2) / (n - 1)
        left = local.unsqueeze(2).expand(-1, -1, n, -1)
        weight = self.readout(torch.cat([inputs, left, left.transpose(1, 2)], -1))
        return delta, s, a * weight

    def potential(self, q, edges, alpha):
        if self.method != "potential":
            raise ValueError("this head supplies no scalar potential")
        edges = _context(q, edges, alpha)
        _, s, weights = self._messages(q, edges, alpha)
        # An unordered pair with constant symmetric weight w has V=w*r²/2.
        return (s * weights).sum((1, 2, 3)) / 4

    def forward(self, q: Tensor, edges: Tensor, alpha: Tensor) -> Tensor:
        if self.method == "potential":
            if torch.is_inference_mode_enabled():
                raise ValueError("use ordinary autograd or no_grad")
            return -gradient(lambda x: self.potential(x, edges, alpha), q)
        edges = _context(q, edges, alpha)
        if self.method == "message":
            return self.graph(
                torch.cat([q, alpha[:, None].expand(-1, q.size(1), -1)], -1), edges
            )
        delta, _, weights = self._messages(q, edges, alpha)
        if self.method == "symmetric":
            weights = (weights + weights.transpose(1, 2)) / 2
        return (delta * weights).sum(2)


def exact_force(q, edges, alpha, law="algebraic"):
    """Known-law control only. s = r² per edge. Positive radial coefficients attract."""
    a = _context(q, edges, alpha)
    delta, s = separation(q)
    if law == "algebraic":
        g = (1 + s).pow(-alpha[:, None, None])
    elif law == "exponential":
        g = (-alpha[:, None, None] * s).exp()
    else:
        raise ValueError("unknown physical law")
    return (a.unsqueeze(-1) * (0.2 + 0.8 * g) * delta).sum(2)


def exact_potential(q, edges, alpha, law="algebraic"):
    """Stable definite integral of the radial coefficient. Count each undirected edge once."""
    a = _context(q, edges, alpha)
    s = separation(q)[1].squeeze(-1)
    k = alpha[:, :, None]
    if law == "algebraic":
        log = torch.log1p(s)
        x = 1 - k
        # Preserve the derivative in alpha at the log limit as well as the position force.
        u = x * log
        small = u.abs() < 1e-4
        t = torch.where(small, u, 0.0)
        series = log * (1 + t * (1 / 2 + t * (1 / 6 + t * (1 / 24 + t / 120))))
        integral = torch.where(small, series, torch.expm1(u) / torch.where(small, 1.0, x))
    elif law == "exponential":
        integral = -torch.expm1(-k * s) / k
    else:
        raise ValueError("unknown physical law")
    return (a * (0.1 * s + 0.4 * integral)).sum((1, 2)) / 2
