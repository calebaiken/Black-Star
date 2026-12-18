"""Dynamics, spectral operators, probabilistic prediction and energy scoring."""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mechanics import smooth_mlp


def rk4(field, state: Tensor, dt: float) -> Tensor:
    """One explicit differentiable step for an autonomous vector field."""
    k1 = field(state)
    k2 = field(state + dt * k1 / 2)
    k3 = field(state + dt * k2 / 2)
    k4 = field(state + dt * k3)
    return state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6


class NeuralODE(nn.Module):
    """Use the same learned vector field at all integration times."""

    def __init__(self, features=2, width=32):
        super().__init__()
        self.field = smooth_mlp(features, features, width)

    def forward(self, initial, dt, steps=1):
        if steps < 1 or dt <= 0:
            raise ValueError("expected positive steps and dt")
        state = initial
        trajectory = []
        for _ in range(steps):
            state = rk4(self.field, state, dt)
            trajectory.append(state)
        return torch.stack(trajectory, dim=-2)


class SpectralLayer(nn.Module):
    def __init__(self, width, modes):
        super().__init__()
        self.weights = nn.Parameter(torch.randn(modes, width, width, 2) / width**0.5)
        self.local = nn.Linear(width, width)

    def forward(self, x):
        # x is [batch, grid, channels]. Retain low frequencies on a periodic grid.
        spectrum = torch.fft.rfft(x, dim=1, norm="ortho")
        k = min(self.weights.shape[0], spectrum.size(1))
        low = torch.einsum(
            "bki,kio->bko", spectrum[:, :k], torch.view_as_complex(self.weights[:k])
        )
        low = F.pad(low, (0, 0, 0, spectrum.size(1) - k))
        field = torch.fft.irfft(low, n=x.size(1), dim=1, norm="ortho")
        return F.gelu(field + self.local(x))


class FourierOperator1d(nn.Module):
    """Periodic grid-to-grid map. The learned Fourier weights transfer across resolutions."""

    def __init__(self, inputs=1, outputs=1, width=16, modes=8, layers=3):
        super().__init__()
        if min(inputs, outputs, width, modes, layers) < 1:
            raise ValueError("all operator sizes must be positive")
        self.net = nn.Sequential(
            nn.Linear(inputs, width),
            *(SpectralLayer(width, modes) for _ in range(layers)),
            nn.Linear(width, outputs),
        )

    def forward(self, x):
        if x.ndim != 3:
            raise ValueError("expected [batch, grid, channels]")
        return self.net(x)


class EnergyModel(nn.Module):
    """Unnormalized energy for ranking candidate states. Lower is preferred."""

    def __init__(self, features=2, width=32):
        super().__init__()
        self.score = smooth_mlp(features, 1, width)

    def forward(self, x):
        # The quadratic tail makes the density integrable for the bounded correction.
        return x.square().sum(-1) / 2 + self.score(x).squeeze(-1)

    def ranking_loss(self, positive, negative):
        if positive.shape != negative.shape:
            raise ValueError("pair each observation with a negative example")
        return F.softplus(self(positive) - self(negative)).mean()


class GaussianRegressor(nn.Module):
    """Conditional diagonal Gaussian for input-dependent measurement noise."""

    def __init__(self, inputs=1, outputs=1, width=32):
        super().__init__()
        self.net = smooth_mlp(inputs, outputs * 2, width)

    def forward(self, x):
        mean, raw = self.net(x).chunk(2, -1)
        return torch.distributions.Normal(mean, F.softplus(raw) + 1e-5)

    def nll(self, x, observed):
        prediction = self(x)
        if prediction.mean.shape != observed.shape:
            raise ValueError("observation shape does not match model output")
        return -prediction.log_prob(observed).sum(-1).mean()
