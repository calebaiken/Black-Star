"""Independent Bernoulli and bounded regression heads, plus masked categorical choice."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .state import ALL, DIM, descriptors


class Router(nn.Module):
    def __init__(
        self,
        width: int = 32,
        *,
        representation: str = "id",
        product: bool = True,
        private: str = "none",
    ):
        super().__init__()
        if (
            width not in (32, 64, 128)
            or private not in ("none", "adapter", "head")
            or representation not in ("id", "semantic", "none")
        ):
            raise ValueError("unknown architecture")
        self.representation = representation
        self.product = product
        self.encoder = nn.Sequential(
            nn.Linear(DIM, width), nn.Tanh(), nn.Linear(width, width), nn.Tanh()
        )
        self.actions = nn.Embedding(len(ALL), width)
        self.readout = nn.Sequential(
            nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, 2)
        )
        self.adapters = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        if private == "adapter":
            self.adapters = nn.ModuleDict({d: nn.Linear(DIM, DIM) for d in ("proof", "clock")})
        if private == "head":
            self.heads = nn.ModuleDict({d: nn.Linear(width, 2) for d in ("proof", "clock")})
            self.readout = self.readout[:-1]
        if representation == "semantic":
            table = torch.tensor([descriptors(a) for a in ALL], dtype=torch.float32)
            self.actions = nn.Sequential(
                nn.Embedding.from_pretrained(table), nn.Linear(table.shape[1], width)
            )
        if representation == "none":
            self.actions.requires_grad_(False)

    def forward(self, x: Tensor, ids: Tensor, domain: str) -> tuple[Tensor, Tensor]:
        if x.ndim != 2 or x.shape[1] != DIM or ids.ndim != 1 or not ids.numel():
            raise ValueError("expected [B,D] states and [A] actions")
        if self.adapters:
            x = self.adapters[domain](x)
        z = self.encoder(x)[:, None, :]
        e = self.actions(ids)[None]
        if self.representation == "none":
            e = torch.zeros_like(e)
        z, e = torch.broadcast_tensors(z, e)
        out = self.readout(
            torch.cat([z, e, z * e if self.product else torch.zeros_like(z)], -1)
        )
        if self.heads:
            out = self.heads[domain](out)
        return out[..., 0], out[..., 1].sigmoid()


def objective(
    logits: Tensor, cost: Tensor, y: Tensor, c: Tensor, valid: Tensor, beta: float = 0.25
) -> Tensor:
    """NaN labels are missing; censored cost can be missing independently of success."""
    if (
        any(t.shape != logits.shape for t in (cost, y, c, valid))
        or valid.dtype != torch.bool
        or not isfinite(beta)
        or beta < 0
    ):
        raise ValueError("invalid loss inputs")
    ok = valid & ~y.isnan()
    measured = valid & ~c.isnan()
    if ((y[ok] != 0) & (y[ok] != 1)).any() or ((c[measured] < 0) | (c[measured] > 1)).any():
        raise ValueError("invalid targets")
    if not ok.any() and not (beta and measured.any()):
        raise ValueError("no usable supervision")
    loss = logits.new_zeros(())
    if ok.any():
        loss = F.binary_cross_entropy_with_logits(logits[ok], y[ok])
    if beta and measured.any():
        loss = loss + beta * F.mse_loss(cost[measured], c[measured])
    return loss


@dataclass(frozen=True)
class Decision:
    index: Tensor
    probability: Tensor
    preference: Tensor
    abstain: Tensor


def choose(
    logits: Tensor,
    cost: Tensor,
    valid: Tensor,
    *,
    penalty: float = 0.0,
    threshold: float = 0.0,
    temperature: float = 1.0,
) -> Decision:
    if (
        logits.ndim != 2
        or valid.shape != logits.shape
        or cost.shape != logits.shape
        or valid.dtype != torch.bool
        or not valid.any(1).all()
    ):
        raise ValueError("each row requires eligible strategies")
    if not (
        0 <= threshold <= 1
        and penalty >= 0
        and temperature > 0
        and isfinite(penalty)
        and isfinite(temperature)
    ):
        raise ValueError("invalid utility")
    if (
        not logits[valid].isfinite().all()
        or not ((cost[valid] >= 0) & (cost[valid] <= 1)).all()
    ):
        raise ValueError("invalid prediction")
    p = (logits / temperature).sigmoid().masked_fill(~valid, 0)
    utility = (p - penalty * cost).masked_fill(~valid, -torch.inf)
    index = utility.argmax(1)
    abstain = p.gather(1, index[:, None]).flatten() < threshold
    return Decision(index.masked_fill(abstain, -1), p, utility.softmax(1), abstain)
