"""Differentiable dynamics in canonical coordinates and Cartesian particle space."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def smooth_mlp(inputs: int, outputs: int, width: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(inputs, width),
        nn.Tanh(),
        nn.Linear(width, width),
        nn.Tanh(),
        nn.Linear(width, outputs),
    )


def gradient(field: nn.Module, x: Tensor) -> Tensor:
    """Differentiate a batch of independent scalar energies, including during evaluation."""
    track = torch.is_grad_enabled()
    with torch.enable_grad():
        if not track or not x.requires_grad:
            x = x.detach().requires_grad_(True)
        return torch.autograd.grad(field(x).sum(), x, create_graph=track)[0]


class HamiltonianNet(nn.Module):
    """Learn autonomous H(q,p) and return (dH/dp, -dH/dq)."""

    def __init__(self, dof=1, width=32):
        super().__init__()
        self.energy = smooth_mlp(2 * dof, 1, width)

    def forward(self, state: Tensor) -> Tensor:
        dq, dp = gradient(self.energy, state).chunk(2, dim=-1)
        return torch.cat((dp, -dq), dim=-1)


class MechanicalLagrangian(nn.Module):
    """L = 1/2 sum_i m_i v_i^2 - V(q), with learned constant diagonal mass."""

    def __init__(self, dof=1, width=32):
        super().__init__()
        self.raw_mass = nn.Parameter(torch.zeros(dof))
        self.potential = smooth_mlp(dof, 1, width)

    @property
    def mass(self) -> Tensor:
        return F.softplus(self.raw_mass) + 1e-5

    def lagrangian(self, state: Tensor) -> Tensor:
        q, v = state.chunk(2, dim=-1)
        return 0.5 * (self.mass * v.square()).sum(-1, keepdim=True) - self.potential(q)

    def forward(self, state: Tensor) -> Tensor:
        if state.shape[-1] != self.raw_mass.numel() * 2:
            raise ValueError("expected concatenated (q,v)")
        q, v = state.chunk(2, dim=-1)
        return torch.cat((v, -gradient(self.potential, q) / self.mass), dim=-1)


class PairwiseForce(nn.Module):
    """Complete graph of identical particles. O(N^2) shared central-force messages."""

    def __init__(self, width=32):
        super().__init__()
        self.radial = smooth_mlp(1, 1, width)

    def forward(self, positions: Tensor) -> Tensor:
        if positions.ndim != 3:
            raise ValueError("expected [batch, particles, dimensions]")
        displacement = positions[:, :, None] - positions[:, None, :]
        r2 = displacement.square().sum(-1, keepdim=True)
        return (self.radial(r2) * displacement).sum(dim=2)
