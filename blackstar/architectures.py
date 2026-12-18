"""Small, differentiable physical models and inference components."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .mechanics import gradient, smooth_mlp
from .operators import NeuralODE
from .transformer import Decoder


def partial(field, coordinates, axis):
    """Per-example derivative for uncoupled scalar fields [N,1]."""
    if field.shape != (len(coordinates), 1):
        raise ValueError("differentiate one scalar field at a time")
    return torch.autograd.grad(field.sum(), coordinates, create_graph=True)[0][:, [axis]]


class FieldPINN(nn.Module):
    def __init__(self, coordinates=1, fields=1, width=24):
        super().__init__()
        self.net = smooth_mlp(coordinates, fields, width)

    def forward(self, points):
        return self.net(points)

    def residual(self, points, equation):
        with torch.enable_grad():
            coords = points.detach().requires_grad_(True)
            return equation(coords, self(coords), partial)


class StateVAE(nn.Module):
    def __init__(self, d=2, latent=2, width=16):
        super().__init__()
        self.encoder = smooth_mlp(d, 2 * latent, width)
        self.decoder = smooth_mlp(latent, d, width)

    def forward(self, x):
        mu, logvar = self.encoder(x).chunk(2, -1)
        logvar = logvar.clamp(-16, 12)
        z = mu + torch.randn_like(mu) * (logvar / 2).exp() if self.training else mu
        kl = 0.5 * (mu.square() + logvar.exp() - logvar - 1).sum(-1)
        return self.decoder(z), kl


class LatentFlow(nn.Module):
    def __init__(self, d=2, latent=4, width=16):
        super().__init__()
        self.encoder = smooth_mlp(d, latent, width)
        self.flow = NeuralODE(latent, width)
        self.decoder = smooth_mlp(latent, d, width)

    def forward(self, x, dt, steps):
        z = self.encoder(x)
        return self.decoder(torch.cat((z[:, None], self.flow(z, dt, steps)), 1))


class BayesianLinear(nn.Module):
    """Factorized Gaussian weights and biases, standard normal prior."""

    def __init__(self, inputs=2, outputs=2):
        super().__init__()
        self.mean = nn.Parameter(torch.zeros(inputs + 1, outputs))
        self.rho = nn.Parameter(torch.full_like(self.mean, -3.0))

    def forward(self, x):
        sigma = F.softplus(self.rho) + 1e-6
        w = self.mean + sigma * torch.randn_like(sigma) if self.training else self.mean
        kl = 0.5 * (self.mean.square() + sigma.square() - 1 - 2 * sigma.log()).sum()
        return x @ w[:-1] + w[-1], kl


class MessageGraph(nn.Module):
    def __init__(self, features=2, width=16, outputs=2):
        super().__init__()
        self.edge = smooth_mlp(2 * features, width, width)
        self.update = smooth_mlp(features + width, outputs, width)

    def forward(self, x, adjacency):
        b, n, d = x.shape
        if adjacency.shape != (b, n, n):
            raise ValueError("expected [batch,nodes,nodes]")
        xi = x[:, :, None].expand(b, n, n, d)
        messages = self.edge(torch.cat((xi, xi.transpose(1, 2)), dim=-1))
        return self.update(torch.cat((x, (messages * adjacency[..., None]).sum(2)), -1))


class Fourier2D(nn.Module):
    """Real even spectral kernels on a rectangular periodic grid."""

    def __init__(self, channels=1, width=8, modes=4, layers=2):
        super().__init__()
        if min(channels, width, modes, layers) < 1:
            raise ValueError("positive sizes required")
        self.lift = nn.Linear(channels, width)
        self.local = nn.ModuleList(nn.Linear(width, width) for _ in range(layers))
        self.weights = nn.ParameterList(
            nn.Parameter(torch.randn(modes, modes, width, width) / math.sqrt(width))
            for _ in range(layers)
        )
        self.out = nn.Linear(width, channels)

    def forward(self, x):
        _, h, w, _ = x.shape
        x = self.lift(x)
        i = torch.arange(h, device=x.device)
        i = torch.minimum(i, h - i)
        j = torch.arange(w // 2 + 1, device=x.device)
        for net, a in zip(self.local, self.weights):
            k = len(a)
            spec = torch.fft.rfft2(x, dim=(1, 2), norm="ortho")
            low = i < k
            count = min(k, len(j))
            out = torch.zeros_like(spec)
            out[:, low, :count] = torch.einsum(
                "bhwi,hwio->bhwo", spec[:, low, :count], a[i[low], :count].to(spec.dtype)
            )
            x = F.gelu(net(x) + torch.fft.irfft2(out, s=(h, w), dim=(1, 2), norm="ortho"))
        return self.out(x)


class StableSequence(nn.Module):
    def __init__(self, features=2, width=16):
        super().__init__()
        self.rate = nn.Parameter(torch.linspace(-4.0, 1.0, width))
        self.drive = nn.Linear(features, width)
        self.read = nn.Linear(width, features)

    def forward(self, x):
        decay = torch.sigmoid(-self.rate)
        state = torch.zeros_like(self.drive(x[:, 0]))
        result = []
        for u in self.drive(x).unbind(1):
            state = decay * state + (1 - decay) * u
            result.append(self.read(state))
        return torch.stack(result, 1)


class Mixture(nn.Module):
    def __init__(self, d=2, experts=3, width=12):
        super().__init__()
        self.gate = nn.Linear(d, experts)
        self.experts = nn.ModuleList(smooth_mlp(d, d, width) for _ in range(experts))

    def forward(self, x):
        weights = self.gate(x).softmax(-1)
        return (torch.stack([m(x) for m in self.experts], -2) * weights.unsqueeze(-1)).sum(-2)


class Fusion(nn.Module):
    def __init__(self, query=1, sensor=2, width=16, heads=2, outputs=2):
        super().__init__()
        self.query = nn.Linear(query, width)
        self.sensor = nn.Linear(sensor, width)
        self.attend = nn.MultiheadAttention(width, heads, batch_first=True)
        self.out = nn.Linear(width, outputs)

    def forward(self, points, observations):
        q = self.query(points)
        kv = self.sensor(observations)
        return self.out(q + self.attend(q, kv, kv, need_weights=False)[0])


class SymbolicNet(nn.Module):
    """Learn products of affine forms in addition to a sparse linear term."""

    def __init__(self, features=2, terms=3):
        super().__init__()
        self.factors = nn.Linear(features, 2 * terms)
        self.mix = nn.Linear(features + terms, 1)

    def forward(self, x):
        u, v = self.factors(x).chunk(2, -1)
        return self.mix(torch.cat((x, u * v), -1))

    def coefficients(self):
        # Symmetric quadratic form in homogeneous coordinates [x,1].
        w = torch.cat((self.factors.weight, self.factors.bias[:, None]), 1)
        u, v = w.chunk(2)
        d = w.size(1) - 1
        a = u.T @ (self.mix.weight[0, d:, None] * v)
        linear = torch.cat((self.mix.weight[0, :d], self.mix.bias))
        a = a + F.pad(linear[None], (0, 0, d, 0))
        return (a + a.T) / 2


class GuidedDecoder(nn.Module):
    def __init__(self, features=2, width=16, heads=2, layers=1, context=32):
        super().__init__()
        self.embed = nn.Linear(features, width)
        self.decoder = Decoder(width, heads, layers, context)
        self.increment = nn.Linear(width, features)
        self.energy = nn.Linear(width, 1)

    def forward(self, x):
        h = self.decoder(self.embed(x))
        return x + self.increment(h), self.energy(h)


class SymplecticStep(nn.Module):
    """Unit mass kick-drift-kick in canonical order [all q, all p]."""

    def __init__(self, dof=1, width=16):
        super().__init__()
        self.potential = smooth_mlp(dof, 1, width)
        # Additive constants cannot affect forces.
        self.potential[-1].bias = None

    def forward(self, z, dt):
        q, p = z.chunk(2, -1)
        p = p - dt / 2 * gradient(self.potential, q)
        q = q + dt * p
        return torch.cat((q, p - dt / 2 * gradient(self.potential, q)), -1)
