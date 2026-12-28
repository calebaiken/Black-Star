"""Context-conditioned mechanical fields. No test coefficients in the input contract."""

from dataclasses import dataclass

import torch
from torch import Tensor, nn

from ..composition.physics_data import decode_array
from ..geometry.particles import Particles, separation
from ..mechanics import gradient, smooth_mlp

DRIVE = 1.75
DIM = {"clock": 4, "graph": 3}


@dataclass(frozen=True)
class Episode:
    """Clock [B,H,3] stores q,v,F. Graph [B,H,N,6] stores q,p,F (planar pairs)."""

    history: Tensor
    probes: Tensor
    edges: Tensor | None = None
    mass: Tensor | None = None

    @classmethod
    def decode(cls, item, system, frames=9):
        fields = {"history", "probes"}
        if system == "graph":
            fields.update(("edges", "mass"))
        if set(item) != fields or system not in DIM:
            raise ValueError("unexpected context fields")
        batch = cls(**{k: decode_array(v) for k, v in item.items()})
        h, x = batch.history, batch.probes
        if h.shape[:2] != (len(x), frames) or not len(x) or x.shape[1] < 1:
            raise ValueError("bad observation or query count")
        if system == "graph":
            if h.ndim != 4 or h.shape[-1] != 6 or x.ndim != 4 or x.shape[2:] != (h.shape[2], 2):
                raise ValueError("expected planar observations and position probes")
            Particles(h[:, 0, :, :2], h[:, 0, :, 2:4], batch.mass, batch.edges)
        elif h.ndim != 3 or h.shape[-1] != 3 or x.ndim != 3 or x.shape[-1] != 3:
            raise ValueError("expected scalar observations and q,v,t probes")
        return batch

    def subset(self, indices):
        return Episode(
            self.history[indices],
            self.probes[indices],
            None if self.edges is None else self.edges[indices],
            None if self.mass is None else self.mass[indices],
        )

    def transform(self, matrix, translation, order):
        """One O(2) action with a relabeling on all observation, query and edge slots."""
        if self.edges is None:
            raise ValueError("not a graph")
        q, p, f = self.history[:, :, order].chunk(3, -1)
        return Episode(
            torch.cat([q @ matrix.T + translation, p @ matrix.T, f @ matrix.T], -1),
            self.probes[:, :, order] @ matrix.T + translation,
            self.edges[:, order][:, :, order],
            self.mass[:, order],
        )


def _pairs(x):
    b, k, n, d = x.shape
    delta, s = separation(x.reshape(b * k, n, d))
    return delta.reshape(b, k, n, n, d), s.reshape(b, k, n, n)


def context(batch, initial=False):
    """The initial control cannot see subsequent states, even through normalization."""
    h = batch.history
    if initial:
        h = h[:, :1].expand_as(h)
    if batch.edges is None:
        return h.flatten(1)
    q, p, force = h.chunk(3, -1)
    a = batch.edges[:, None]
    s = _pairs(q)[1]
    total = (a * s).sum((-1, -2))
    if (total <= 1e-12).any():
        raise ValueError("unresolved coincident graph")
    centered = q - q.mean(-2, keepdim=True)
    # Minus the virial divided by the weighted second moment is the mean
    # radial coefficient weighted by w*s. No particular radial law is assumed.
    virial = -2 * (centered * force).sum((-1, -2)) / total
    spread = total / a.sum((-1, -2))
    speed = (p / batch.mass[:, None]).square().mean((-1, -2))
    return torch.stack([spread, virial, 4 * (virial - virial[:, :1]), speed], -1).flatten(1)


def library(x, edges=None):
    """Columns are forces. Inputs are clock [B,K,(q,v,t)] or graph [B,K,N,2]."""
    if edges is None:
        q, v, t = x.unbind(-1)
        return torch.stack([-q, -(q**3), -v, torch.cos(DRIVE * t)], -1)
    delta, s = _pairs(x)
    differences = delta * edges[:, None, :, :, None]
    weights = torch.stack([torch.ones_like(s), s, 1 / (1 + s)], -1)
    return (differences.unsqueeze(-1) * weights.unsqueeze(-2)).sum(3)


def combine(features, coeff):
    return torch.einsum("b...c,bc->b...", features, coeff)


def _expanded(code, x):
    return code.reshape(len(code), *([1] * (x.ndim - 1)), -1).expand(*x.shape, -1)


def energy_basis(coeff, x, edges=None):
    """Potential energy only. Damping and forcing are separate channels."""
    if edges is None:
        q = x[..., 0]
        return 0.5 * coeff[:, 0:1] * q.square() + 0.25 * coeff[:, 1:2] * q.pow(4)
    s = _pairs(x)[1]
    pair = combine(torch.stack([s / 2, s.square() / 4, s.log1p() / 2], -1), coeff)
    return (pair * edges[:, None]).sum((-1, -2)) / 2


class Field(nn.Module):
    """Encode once and hold the code fixed when varying the probe or differentiating V."""

    def __init__(self, plan, system, kind):
        super().__init__()
        if kind not in plan["models"][system]:
            raise ValueError("unknown field")
        self.system, self.kind = system, kind
        dim, width = plan["codes"], plan["width"]
        data = 3 if system == "clock" else 4
        self.encoder = smooth_mlp(plan[system]["window"] * data, dim, width)
        self.linear = kind in ("basis", "initial", "hybrid")
        if self.linear:
            self.coefficients = nn.Linear(dim, DIM[system])
        if kind == "direct":
            inputs, outputs = (3, 1) if system == "clock" else (4, 2)
            self.readout = smooth_mlp(dim + inputs, outputs, width)
        elif kind in ("equivariant", "potential", "hybrid"):
            self.readout = smooth_mlp(dim + 1, 1, width)

    def encode(self, batch):
        return self.encoder(context(batch, self.kind == "initial"))

    def potential(self, code, x, edges=None):
        if self.kind in ("equivariant", "direct"):
            raise ValueError("no supplied scalar potential")
        v = energy_basis(self.coefficients(code), x, edges) if self.linear else 0
        if self.kind in ("potential", "hybrid"):
            s = x[..., 0].square() if edges is None else _pairs(x)[1]
            raw = self.readout(torch.cat([_expanded(code, s), s.unsqueeze(-1)], -1)).squeeze(-1)
            value = 0.2 * raw.tanh() if self.kind == "hybrid" else raw
            v = v + (value if edges is None else (edges[:, None] * value).sum((-1, -2)) / 2)
        return v

    def force(self, code, x, edges=None):
        if (edges is None) != (self.system == "clock"):
            raise ValueError("wrong system")
        if self.kind in ("basis", "initial"):
            return combine(library(x, edges), self.coefficients(code))
        if self.kind in ("potential", "hybrid"):
            f = -gradient(lambda y: self.potential(code, y, edges), x)
            if edges is not None:
                return f
            f = f[..., 0]
            if self.kind == "hybrid":
                f = f + combine(library(x)[..., 2:], self.coefficients(code)[:, 2:])
            return f
        if self.system == "clock":
            return self.readout(torch.cat([_expanded(code, x[..., 0]), x], -1)).squeeze(-1)
        delta, s = _pairs(x)
        z = _expanded(code, s)
        if self.kind == "equivariant":
            messages = delta * self.readout(torch.cat([z, s.unsqueeze(-1)], -1))
        else:
            left, right = torch.broadcast_tensors(x.unsqueeze(3), x.unsqueeze(2))
            messages = self.readout(torch.cat([z, left, right], -1))
        return (messages * edges[:, None, :, :, None]).sum(3)

    def forward(self, batch):
        return self.force(self.encode(batch), batch.probes, batch.edges)
