"""One-step models sharing a state convention. External sources are explicit."""

import torch
from torch import nn

from ..architectures import SymplecticStep
from ..mechanics import HamiltonianNet, MechanicalLagrangian, smooth_mlp
from .mechanics import external, impulse, rk4, size

LOSS_METHODS = (
    "data",
    "equation",
    "balance",
    "combined",
    "scaled",
    "adaptive",
    "grad_balance",
    "projection",
)
ARCHITECTURES = ("parity", "neural_ode", "force", "hamiltonian", "lagrangian", "symplectic")
METHODS = LOSS_METHODS + ARCHITECTURES


def transition_inputs(system, t, z):
    """Known state and drive phase, shared by the transition and its encoder view."""
    if system == "driven":
        return torch.cat((z, (2 * t).cos(), (2 * t).sin()), -1)
    return z


class Transition(nn.Module):
    def __init__(self, system, method, width):
        super().__init__()
        self.system = system
        self.method = method
        d = size(system)
        inputs = d + 2 * (system == "driven")
        if method in LOSS_METHODS + ("parity", "neural_ode"):
            self.net = smooth_mlp(inputs, d, width)
        elif method == "force":
            self.net = smooth_mlp(1, 1, width)
        elif method == "hamiltonian":
            self.net = HamiltonianNet(d // 2, width)
        elif method == "lagrangian":
            self.net = MechanicalLagrangian(d // 2, width)
        elif method == "symplectic":
            self.net = SymplecticStep(d // 2, width)
        else:
            raise ValueError("unknown architecture")

    def inputs(self, t, z):
        return transition_inputs(self.system, t, z)

    def field(self, t, z):
        if self.method == "neural_ode":
            return self.net(self.inputs(t, z))
        q, v = z.chunk(2, -1)
        if self.method == "force":
            dq = v
            if self.system == "gravity":
                acc = q * self.net(q.square().sum(-1, keepdim=True))
            else:
                acc = 0.5 * (self.net(q) - self.net(-q))
        elif self.method in ("hamiltonian", "lagrangian"):
            dq, acc = self.net(z).chunk(2, -1)
        else:
            raise ValueError("not a continuous model")
        return torch.cat((dq, acc + external(self.system, t, v)), -1)

    def forward(self, t, z, h):
        if t.shape != (*z.shape[:-1], 1) or z.shape[-1] != size(self.system) or h <= 0:
            raise ValueError("expected matching time, state and positive time step")
        if self.method == "symplectic":
            first = impulse(self.system, t, z, h / 2)
            return impulse(self.system, t + h / 2, self.net(first, h), h / 2)
        if self.method in LOSS_METHODS + ("parity",):
            x = self.inputs(t, z)
            estimate = self.net(x)
            if self.method == "parity":
                # Simultaneous sign reversal of state and drive (half a forcing period).
                estimate = 0.5 * (estimate - self.net(-x))
            return z + h * estimate
        return rk4(self.field, t, z, h)
