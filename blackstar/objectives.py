"""Dimensionless losses on continuous predictions and component gradient diagnostics."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F


@dataclass
class Objective:
    weights: dict[str, float]
    scales: dict[str, float] = field(default_factory=dict)
    mode: str = "fixed"

    def __call__(self, errors, parameters, progress=1.0, diagnose=False):
        if self.mode not in ("fixed", "ramp", "adaptive") or not 0 <= progress <= 1:
            raise ValueError("invalid weighting")
        if "data" not in errors or set(self.weights) - errors.keys():
            raise ValueError("missing loss residual")
        params = [p for p in parameters if p.requires_grad]
        losses = {}
        gradients = {}
        for key in ("data", *self.weights):
            scale = self.scales.get(key, 1.0)
            if scale <= 0 or self.weights.get(key, 1) < 0:
                raise ValueError("invalid scale or weight")
            if not errors[key].requires_grad:
                raise ValueError("only differentiable residuals")
            losses[key] = (errors[key] / scale).square().mean()
            if diagnose or self.mode == "adaptive":
                g = torch.autograd.grad(
                    losses[key], params, retain_graph=True, allow_unused=True
                )
                gradients[key] = torch.cat(
                    [
                        (v if v is not None else torch.zeros_like(p)).flatten()
                        for v, p in zip(g, params)
                    ]
                )
        total = losses["data"]
        log = {}
        for key, loss in losses.items():
            weight = self.weights.get(key, 1.0)
            if key != "data":
                if self.mode == "ramp":
                    weight *= progress
                if self.mode == "adaptive":
                    weight *= float(
                        (gradients["data"].norm() / (gradients[key].norm() + 1e-12)).clamp(
                            0.05, 20
                        )
                    )
                total = total + weight * loss
            if diagnose:
                log[key] = {
                    "mse": loss.item(),
                    "weight": weight,
                    "norm": gradients[key].norm().item(),
                    "cosine": F.cosine_similarity(
                        gradients["data"], gradients[key], dim=0
                    ).item(),
                }
        return total, log
