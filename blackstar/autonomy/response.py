"""Interventions on the response to weak graph forces, with identical trainable tensors."""

import torch
from torch import nn

from .design import matched
from .fields import Field, combine, context, energy_basis, library
from .laws import ForceTask, fixed, names

__all__ = ["audit", "build", "fixed", "names", "task"]


def project(theta, s, virial):
    """Nearest (a,b,c) with g(s)=a+b*s+c/(1+s)=virial, in these coordinates."""
    normal = torch.stack([torch.ones_like(s), s, 1 / (1 + s)], -1)
    offset = virial - (theta * normal).sum(-1)
    return theta + (offset / normal.square().sum(-1)).unsqueeze(-1) * normal


def trend(batch, s, virial, scale, ridge):
    """Regularized single-column estimate. Only positions and forces at observed times."""
    q, _, f = batch.history.chunk(3, -1)
    base, linear, _ = library(q, batch.edges).unbind(-1)
    delta = linear - s[:, None, None, None] * base
    residual = f - virial[:, None, None, None] * base
    axes = (1, 2, 3)
    slope = (delta * residual).sum(axes) / (delta.square().sum(axes) + ridge)
    return slope * s / scale


class Response(nn.Module):
    linear = True
    system = "graph"

    def __init__(self, plan, kind):
        super().__init__()
        if kind not in plan["models"]["graph"]:
            raise ValueError("unknown response condition")
        self.kind = kind
        self.config = plan["response"]
        self.network = Field(plan, "graph", "basis")
        self.weighted = kind not in ("basis", "scaled")

    def encode(self, batch):
        """Freeze just three coefficients. The untransformed condition is the prior estimator."""
        if batch.edges is None:
            raise ValueError("expected graph history")
        ctx = context(batch, initial=self.kind == "snapshot")
        unscaled = self.kind in ("basis", "weighted")
        s, virial = ctx[:, 0], ctx[:, 1]
        scale = virial.abs().clamp_min(self.config["minimum"])
        if not unscaled:
            spread, g, diff, speed = ctx.reshape(len(ctx), -1, 4).unbind(-1)
            diff = diff / scale[:, None]
            if self.kind == "trend":
                diff[:, 0] = trend(batch, s, virial, scale, self.config["ridge"])
            ctx = torch.stack([spread, g / scale[:, None], diff, speed], -1).flatten(1)
        raw = self.network.coefficients(self.network.encoder(ctx))
        if unscaled:
            return raw
        theta = raw * scale[:, None]
        return (
            project(theta, s, virial) if self.kind in ("anchor", "snapshot", "trend") else theta
        )

    @staticmethod
    def coefficients(code):
        return code

    @staticmethod
    def force(code, x, edges):
        return combine(library(x, edges), code)

    @staticmethod
    def potential(code, x, edges):
        return energy_basis(code, x, edges)

    def forward(self, batch):
        return self.force(self.encode(batch), batch.probes, batch.edges)


class ResponseTask(ForceTask):
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        super().__init__(plan, stage, name, seed, development, banks, prefixes)
        self.extra["initial_only"] = name == "graph_snapshot"
        # Initial-only by construction. The same weight applies to both members of each pair.
        g = context(self.train, initial=True)[:, 1]
        cfg = plan["response"]
        self.factor = cfg["reference"] / g.abs().clamp_min(cfg["minimum"])

    def loss(self, model, indices, step):
        residual = model(self.train.subset(indices)) - self.targets[indices]
        if model.weighted:
            residual = residual * self.factor[indices, None, None, None]
        return residual.square().mean(), residual.numel()


task = ResponseTask


def build(plan, name):
    system, kind = name.split("_")
    if system != "graph":
        raise ValueError("response needs a graph")
    return Response(plan, kind)


def audit(stage, records, plan):
    matched(
        records,
        names(plan, stage),
        [
            "labels",
            "presentations",
            "settings",
            "exposure_sha256",
            "order_sha256",
            "initial_sha256",
            "parameters",
        ],
    )
