"""COSMOS transition adapters. The circular action chart is restricted to harmonic motion."""

import math

import torch
from torch import Tensor, nn

from ..guidance.mechanics import OPEN, balance
from ..guidance.models import Transition
from ..mechanics import gradient, smooth_mlp
from .phase import phase_loss
from .tensors import compatible, real

OSCILLATORS = ("harmonic", "duffing", "pendulum", "damped", "driven")
RESIDUAL = ("data", "balance", "phase")
STRUCTURED = ("hamiltonian", "lagrangian", "symplectic", "symplectic_phase")
ACTION = ("action", "action_phase")
PHASE = ("phase", "symplectic_phase", "action_phase")


def methods(system: str) -> tuple[str, ...]:
    if system not in OSCILLATORS:
        raise ValueError("unregistered system")
    if system in OPEN:
        return ("data", "balance", "symplectic")
    return RESIDUAL + STRUCTURED + (ACTION if system == "harmonic" else ())


class ActionAngle(nn.Module):
    """Learn H(I), I=(q²+p²)/2. The update rotates by h dH/dI without evaluating atan2."""

    def __init__(self, system: str, width: int = 24):
        super().__init__()
        if system != "harmonic":
            raise ValueError("the circular action is specified only for unit harmonic motion")
        self.system = system
        self.net = smooth_mlp(1, 1, width)

    def hamiltonian(self, action: Tensor) -> Tensor:
        return action * self.net(action)

    def forward(self, time: Tensor, z: Tensor, h: float) -> Tensor:
        if z.ndim < 2 or z.size(-1) != 2 or not math.isfinite(h) or h <= 0:
            raise ValueError("expected harmonic phase-space pairs and positive h")
        real(z, tuple(z.shape))
        real(time, (*z.shape[:-1], 1))
        compatible(time, z)
        if torch.is_inference_mode_enabled():
            raise ValueError("energy gradients require no_grad or normal autograd mode")
        angle = h * gradient(self.hamiltonian, z.square().sum(-1, keepdim=True) / 2)
        q, p = z.chunk(2, -1)
        return angle.cos() * z + angle.sin() * torch.cat([p, -q], -1)


def transition(system: str, method: str, width: int = 24) -> nn.Module:
    if method not in methods(system):
        raise ValueError("model outside registered domain")
    if method in ACTION:
        return ActionAngle(system, width)
    base = {"phase": "data", "symplectic_phase": "symplectic"}.get(method, method)
    return Transition(system, base, width)


def learned_energy(model: nn.Module, states: Tensor) -> Tensor | None:
    """Model energies in their own gauge. Residual models have none."""
    if isinstance(model, ActionAngle):
        return model.hamiltonian(states.square().sum(-1, keepdim=True) / 2).squeeze(-1)
    if model.method == "hamiltonian":
        return model.net.energy(states).squeeze(-1)
    if model.method in ("symplectic", "lagrangian"):
        q, v = states.chunk(2, -1)
        mass = model.net.mass if model.method == "lagrangian" else 1.0
        return (model.net.potential(q) + 0.5 * mass * v.square()).squeeze(-1)
    return None


def predict_segment(model: nn.Module, time: Tensor, z: Tensor, h: float, length: int) -> Tensor:
    """Autoregressive training segment, preserving gradients through every step."""
    if type(length) != int or not 1 <= length <= 16:
        raise ValueError("training rollout length outside [1,16]")
    states = [z]
    for i in range(length):
        states.append(model(time + i * h, states[-1], h))
    return torch.stack(states, 1)


def objective(
    system: str,
    method: str,
    time: Tensor,
    states: Tensor,
    truth: Tensor,
    h: float,
    weight: float,
) -> Tensor:
    """Every method receives all successor targets. Only balance uses the true energy law."""
    if (
        method not in methods(system)
        or states.ndim != 3
        or states.shape != truth.shape
        or states.size(1) < 2
    ):
        raise ValueError("invalid rollout comparison")
    pred, target = states[:, 1:], truth[:, 1:]
    mse = (pred - target).square().mean()
    if method == "balance":
        times = (
            time[:, None, :]
            + h
            * torch.arange(pred.size(1), device=pred.device, dtype=pred.dtype)[None, :, None]
        )
        work = balance(system, times, states[:, :-1], pred, h)
        return mse + weight * work.square().mean()
    if method in PHASE:
        return mse + weight * phase_loss(pred, target)
    return mse
