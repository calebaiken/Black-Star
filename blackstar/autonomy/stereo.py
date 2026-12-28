"""Two stereographic charts and batch geodesics for learned 2×2 Riemannian metrics."""

import torch
from torch import nn
from torch.nn import functional as F

from ..mechanics import smooth_mlp

FIELDS = ("metric", "calibrated", "conformal")


def _dot(x, y):
    return (x * y).sum(-1, keepdim=True)


def local(x, v, radius, sign):
    """u=(X,Y)/(R+sign*Z), with measurement validity checked before chart inversion."""
    if (
        x.ndim != 2
        or x.shape[-1] != 3
        or x.shape != v.shape
        or x.dtype != torch.float64
        or x.dtype != v.dtype
        or sign not in (-1, 1)
        or not 0 < radius < 1e6
        or not x.isfinite().all()
        or not v.isfinite().all()
        or ((x.norm(dim=-1) - radius).abs() > 1e-10 * radius).any()
        or (_dot(x, v).abs() > 1e-10 * radius * (1 + v.norm(dim=-1, keepdim=True))).any()
    ):
        raise ValueError("invalid base point or tangent")
    denom = radius + sign * x[:, 2:]
    if (denom <= 1e-6 * radius).any():
        raise ValueError("outside regular stereographic patch")
    q = x[:, :2] / denom
    return q, (v[:, :2] - sign * q * v[:, 2:]) / denom


def lift(q, u, radius, sign, a=None):
    """Ambient position, velocity and (optionally) acceleration by twice differentiating X."""
    if sign not in (-1, 1) or q.shape != u.shape or q.shape[-1] != 2 or not 0 < radius < 1e6:
        raise ValueError("invalid chart inputs")
    s = _dot(q, q)
    x = radius * torch.cat([2 * q, sign * (1 - s)], -1) / (1 + s)
    h = _dot(q, u)
    v = (2 * radius * torch.cat([u, -sign * h], -1) - 2 * h * x) / (1 + s)
    if a is None:
        return x, v
    k = _dot(q, a) + _dot(u, u)
    acceleration = (2 * radius * torch.cat([a, -sign * k], -1) - 2 * k * x - 4 * h * v) / (
        1 + s
    )
    return x, v, acceleration


def transition(q):
    """Jacobian of inversion u↦u/‖u‖², valid only on the overlap."""
    s = _dot(q, q).unsqueeze(-1)
    if (s < 1e-12).any():
        raise ValueError("charts do not overlap")
    eye = torch.eye(2, dtype=q.dtype, device=q.device)
    return (eye - 2 * q.unsqueeze(-1) * q.unsqueeze(-2) / s) / s


def exact_metric(q, radius):
    scale = 2 * radius / (1 + _dot(q, q))
    return torch.diag_embed(scale.square().expand(-1, 2))


def exact_acceleration(q, u):
    return (4 * _dot(q, u) * u - 2 * _dot(u, u) * q) / (1 + _dot(q, q))


class PositiveMetric(nn.Module):
    """Lower triangular factor in one chart, or a radial conformal scalar. No hidden gauge."""

    def __init__(self, kind, width, epsilon):
        super().__init__()
        if kind not in FIELDS or not 0 < epsilon < 1:
            raise ValueError("invalid SPD parameterization")
        self.radial = kind == "conformal"
        self.epsilon = epsilon
        self.field = smooth_mlp(1, 1, width) if self.radial else smooth_mlp(2, 3, width)

    def forward(self, q):
        if q.ndim != 2 or q.shape[1] != 2:
            raise ValueError("expected [B,2] chart coordinates")
        eye = torch.eye(2, dtype=q.dtype, device=q.device)
        if self.radial:
            a = F.softplus(self.field(_dot(q, q)))
            return (a.square() + self.epsilon).unsqueeze(-1) * eye
        a, b, c = self.field(q).unbind(-1)
        lower = torch.stack((F.softplus(a), torch.zeros_like(a), b, F.softplus(c)), -1).reshape(
            -1, 2, 2
        )
        return lower @ lower.mT + self.epsilon * eye


def connection(model, q):
    """Independent rows permit differentiating scalar component sums. Never mix examples."""
    track = torch.is_grad_enabled()
    if torch.is_inference_mode_enabled():
        raise ValueError("connection requires coordinate gradients")
    with torch.enable_grad():
        if not q.requires_grad:
            q = q.detach().requires_grad_(True)
        g = model(q)
        entries = [
            torch.autograd.grad(g[:, i, j].sum(), q, create_graph=track, retain_graph=True)[0]
            for i, j in ((0, 0), (0, 1), (1, 1))
        ]
        dg = torch.stack([entries[0], entries[1], entries[1], entries[2]], 1).view(-1, 2, 2, 2)
        lower = 0.5 * (dg + dg.transpose(2, 3) - dg.permute(0, 3, 1, 2))
        gamma = torch.linalg.solve(g, lower.flatten(2)).view_as(lower)
    return (g, gamma) if track else (g.detach(), gamma.detach())


def intrinsic(model, name, q, u):
    if name == "supplied":
        return exact_acceleration(q, u), None
    if name == "chart":
        return model(torch.cat([q, u], 1)), None
    g, gamma = connection(model, q)
    return -torch.einsum("bijk,bj,bk->bi", gamma, u, u), g


def ambient(model, name, x, v, radius, sign=1):
    if name in ("ambient", "projected"):
        return model(torch.cat([x, v], 1)), None
    q, u = local(x, v, radius, sign)
    a, g = intrinsic(model, name, q, u)
    return lift(q, u, radius, sign, a)[2], g
