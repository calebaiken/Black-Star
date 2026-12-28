"""A small, explicit symbolic library. Recovery claims require evidence of identifiability."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .fields import library

SUPPORTS = {
    "clock": ((0,), (0, 1), (0, 2), (0, 3)),
    "graph": ((0,), (0, 1), (2,)),
}


@dataclass(frozen=True)
class Estimate:
    coefficients: Tensor
    rank: Tensor
    relative_gap: Tensor
    residual: Tensor
    compatible: Tensor
    family: tuple[str, ...]


def classify(system, coef):
    """Classify a support with signs. No labels from the true field are needed."""
    if system == "clock":
        k, b, damping, drive = coef
        if k > 0 and damping >= 0 and drive >= 0:
            if b:
                return "hard" if b > 0 else "soft"
            if damping:
                return "damped"
            return "driven" if drive else "harmonic"
    elif system == "graph":
        a, b, c = coef
        if not c and not b and a:
            return "pull" if a > 0 else "push"
        if a < 0 and b > 0:
            return "core"
        if c < 0:
            return "screened"
    return "outside"


def identify(system, features, force):
    """Solve all registered supports by truncated SVD. Full column rank is a conservative gate.

    The best force approximation remains useful for prediction even if correspondence
    with a unique law cannot be asserted. Only an exact-data compatibility test is made.
    """
    if (
        system not in SUPPORTS
        or features.shape[:-1] != force.shape
        or features.ndim < 3
        or features.shape[-1] != (4 if system == "clock" else 3)
        or not features.isfinite().all()
        or not force.isfinite().all()
    ):
        raise ValueError("expected bounded, finite design and force tensors")
    x = features.flatten(1, -2)
    y = force.flatten(1).unsqueeze(-1)
    singular = torch.linalg.svdvals(x)
    cutoff = (singular[:, :1] * 1e-8).clamp_min(1e-10)
    rank = (singular > cutoff).sum(-1)
    gap = torch.where(
        rank == x.size(-1), singular[:, -1] / singular[:, 0].clamp_min(1e-10), 0.0
    )
    best = torch.full_like(gap, torch.inf)
    values = x.new_zeros((len(x), x.size(-1)))
    for support in SUPPORTS[system]:
        selected = x[..., list(support)]
        coefficients = torch.linalg.pinv(selected, rtol=1e-8, atol=1e-10) @ y
        residual = (selected @ coefficients - y).square().mean((1, 2)).sqrt()
        cost = residual + len(support) * 1e-10
        take = cost < best
        best = torch.minimum(best, cost)
        full = torch.zeros_like(values)
        full[:, list(support)] = coefficients.squeeze(-1)
        values = torch.where(take[:, None], full, values)
    family = tuple(classify(system, row) for row in values.tolist())
    plausible = torch.tensor([name != "outside" for name in family], device=x.device)
    error = (x @ values.unsqueeze(-1) - y).square().mean((1, 2)).sqrt()
    compatible = (rank == x.size(-1)) & plausible & (error <= 1e-8)
    return Estimate(values, rank, gap, error, compatible, family)


def from_history(batch, count, spacing):
    if not 1 <= count <= batch.history.shape[1] or spacing <= 0:
        raise ValueError("invalid history prefix")
    history = batch.history[:, :count]
    if batch.edges is None:
        t = torch.arange(count, dtype=history.dtype, device=history.device) * spacing
        x = torch.cat([history[..., :2], t.expand(len(history), -1).unsqueeze(-1)], -1)
        return identify("clock", library(x), history[..., 2])
    x = history[..., :2]
    return identify("graph", library(x, batch.edges), history[..., 4:])
