"""Continuous fields, operator learning and interpretable feature libraries."""

import torch
from torch import Tensor, nn

from .mechanics import smooth_mlp


class OscillatorPINN(nn.Module):
    """Solve x'' + x = 0 in dimensionless time, with x(0)=1 and x'(0)=0."""

    def __init__(self, width=32):
        super().__init__()
        self.correction = smooth_mlp(1, 1, width)

    def forward(self, t: Tensor) -> Tensor:
        if t.ndim != 2 or t.size(-1) != 1:
            raise ValueError("expected time [points, 1]")
        return 1 + t.square() * self.correction(t)

    def residual(self, t: Tensor) -> Tensor:
        track = torch.is_grad_enabled()
        with torch.enable_grad():
            if not track or not t.requires_grad:
                t = t.detach().requires_grad_(True)
            x = self(t)
            velocity = torch.autograd.grad(x.sum(), t, create_graph=True)[0]
            acceleration = torch.autograd.grad(velocity.sum(), t, create_graph=track)[0]
            residual = acceleration + x
        return residual if track else residual.detach()


class DeepONet(nn.Module):
    """Encode sampled functions and evaluate a scalar field on shared query points."""

    def __init__(self, sensors: int, coordinates=1, rank=16, width=32):
        super().__init__()
        self.branch = smooth_mlp(sensors, rank, width)
        self.trunk = smooth_mlp(coordinates, rank, width)
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, samples: Tensor, points: Tensor) -> Tensor:
        if samples.ndim != 2 or points.ndim != 2:
            raise ValueError("expected [batch, sensors] and [queries, coordinates]")
        return self.branch(samples) @ self.trunk(points).T + self.bias


class EquationLibrary(nn.Module):
    """Learn signed coefficients of explicit basis functions for a scalar derivative."""

    terms = ("1", "q", "v", "q^2", "q*v", "v^2", "q^3", "sin(q)")

    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(len(self.terms)))

    def forward(self, states: Tensor) -> Tensor:
        q, v = states.unbind(-1)
        basis = torch.stack(
            (torch.ones_like(q), q, v, q**2, q * v, v**2, q**3, torch.sin(q)), dim=-1
        )
        return basis @ self.coefficients

    @torch.no_grad()
    def equation(self, threshold=0.0) -> dict[str, float]:
        return {
            k: v for k, v in zip(self.terms, self.coefficients.tolist()) if abs(v) > threshold
        }
