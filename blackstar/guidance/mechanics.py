"""Dimensionless states [batch, 2*d] = [all q, all velocities], time [batch, 1]."""

import math

import torch

from ..mechanics import smooth_mlp
from ..oscillator import trajectories

SYSTEMS = ("harmonic", "duffing", "damped", "driven", "pendulum", "gravity")
OPEN = ("damped", "driven")


def size(system):
    if system not in SYSTEMS:
        raise ValueError("unknown mechanical system")
    return 4 if system == "gravity" else 2


def external(system, t, v):
    if system == "damped":
        return -0.2 * v
    if system == "driven":
        return 0.3 * (2 * t).cos()
    return torch.zeros_like(v)


def acceleration(system, q):
    if system == "gravity":
        return -q / torch.linalg.vector_norm(q, dim=-1, keepdim=True).pow(3)
    if system == "pendulum":
        return -q.sin()
    if system == "duffing":
        return -q - q**3
    if system in ("harmonic", "damped", "driven"):
        return -q
    raise ValueError("unknown force")


def rhs(system, t, z):
    q, v = z.chunk(2, -1)
    return torch.cat((v, acceleration(system, q) + external(system, t, v)), -1)


def energy(system, z):
    q, v = z.chunk(2, -1)
    if system == "gravity":
        return 0.5 * v.square().sum(-1) - q.norm(dim=-1).reciprocal()
    if system == "pendulum":
        return 0.5 * v.squeeze(-1).square() + 1 - q.squeeze(-1).cos()
    e = 0.5 * z.square().sum(-1)
    return e + 0.25 * q.squeeze(-1) ** 4 if system == "duffing" else e


def power(system, t, z):
    v = z.chunk(2, -1)[1]
    return (v * external(system, t, v)).sum(-1)


def balance(system, t, z, pred, h):
    difference = energy(system, pred) - energy(system, z)
    if system in OPEN:
        difference = difference - 0.5 * h * (power(system, t, z) + power(system, t + h, pred))
    return difference


def rk4(field, t, z, h):
    k1 = field(t, z)
    k2 = field(t + h / 2, z + h * k1 / 2)
    k3 = field(t + h / 2, z + h * k2 / 2)
    k4 = field(t + h, z + h * k3)
    return z + (h / 6) * (k1 + 2 * (k2 + k3) + k4)


def impulse(system, t, z, h):
    """Exact velocity subflow over [t,t+h] at fixed position."""
    q, v = z.chunk(2, -1)
    if system == "damped":
        v = v * math.exp(-0.2 * h)
    elif system == "driven":
        v = v + 0.15 * ((2 * (t + h)).sin() - (2 * t).sin())
    return torch.cat((q, v), -1)


def classical(system, method, t, z, h):
    if method == "euler":
        return z + h * rhs(system, t, z)
    if method == "rk4":
        return rk4(lambda time, y: rhs(system, time, y), t, z, h)
    if method == "verlet":
        q, v = impulse(system, t, z, h / 2).chunk(2, -1)
        v = v + h / 2 * acceleration(system, q)
        q = q + h * v
        v = v + h / 2 * acceleration(system, q)
        return impulse(system, t + h / 2, torch.cat((q, v), -1), h / 2)
    raise ValueError("unknown classical control")


def initial(system, a, phase, e=None, rotation=None):
    """Energy-level amplitude, or orbital elements (a, true anomaly, e, apsis)."""
    if system == "gravity":
        if e is None or rotation is None or (e < 0).any() or (e >= 1).any() or (a <= 0).any():
            raise ValueError("bound elliptic orbit required")
        p = a * (1 - e.square())
        r = p / (1 + e * phase.cos())
        theta = phase + rotation
        return torch.stack(
            (
                r * theta.cos(),
                r * theta.sin(),
                -(theta.sin() + e * rotation.sin()) / p.sqrt(),
                (theta.cos() + e * rotation.cos()) / p.sqrt(),
            ),
            -1,
        )
    q = a * phase.cos()
    v = -a * phase.sin()
    if system == "duffing":
        v = v * (1 + 0.5 * (a.square() + q.square())).sqrt()
    elif system == "pendulum":
        v = (
            -2
            * phase.sin().sign()
            * ((a / 2).sin().square() - (q / 2).sin().square()).clamp_min(0).sqrt()
        )
    return torch.stack((q, v), -1)


def training_data(system, seed, cfg):
    """Replay the residual model's legacy RNG stream, independent of model construction."""
    h = cfg["dt"]
    n = cfg["batch"]
    chunks = []
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        d = size(system)
        smooth_mlp(d + 2 * (system == "driven"), d, cfg["width"])
        for _ in range(cfg["steps"]):
            a = torch.rand(n) * 0.5 + (1 if system == "gravity" else 0.5)
            phase = 2 * torch.pi * torch.rand(n)
            t = torch.rand(n, 1) * torch.pi if system == "driven" else torch.zeros(n, 1)
            if system == "gravity":
                z = initial(
                    system, a, phase, torch.rand(n) * 0.15, torch.rand(n) * 2 * torch.pi
                )
            else:
                z = initial(system, a, phase)
            if system == "harmonic":
                z, y = trajectories(a, phase, 2, h).unbind(1)
            chunks.append((t, z, y if system == "harmonic" else z))
    time, start, target = (torch.stack(xs) for xs in zip(*chunks))
    if system != "harmonic":
        target = start.double()
        for i in range(8):
            target = classical(system, "rk4", time.double() + h * i / 8, target, h / 8)
        target = target.float()
    return time, start, target


def evaluation_starts(system, count):
    k = torch.arange(count, dtype=torch.float64)
    phase = k * 2 * torch.pi / count
    start_time = (
        torch.pi * ((k * 7) % count) / count if system == "driven" else torch.zeros_like(k)
    )[:, None]
    if system == "gravity":
        orbit = {
            "interpolation": (1.25, 0.1),
            "extrapolation": (1.75, 0.1),
            "eccentricity": (1.25, 0.32),
        }
        return {
            split: (
                start_time,
                initial(system, k * 0 + a, phase, k * 0 + e, math.sqrt(2) * phase),
            )
            for split, (a, e) in orbit.items()
        }
    return {
        split: (start_time, initial(system, k * 0 + a, phase))
        for split, a in [("interpolation", 0.75), ("extrapolation", 1.25)]
    }


def scales(system, z):
    """Characteristic position, velocity and energy evaluated at training scales."""
    if system == "gravity":
        q, v, e = 1.25, 1.25**-0.5, 0.4
    else:
        q = 1.0
        e = {"duffing": 0.75, "pendulum": 1 - math.cos(1.0)}.get(system, 0.5)
        v = math.sqrt(2 * e)
    d = size(system) // 2
    return z.new_tensor([q] * d + [v] * d), e
