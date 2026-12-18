"""Dimensionless, double precision initial-value and field benchmarks."""

import math
import time

import torch

from .mechanics import smooth_mlp

CLASSICAL = ("harmonic", "damped", "driven", "duffing", "pendulum", "double", "gravity")
FIELDS = ("heat", "wave", "burgers", "heat2d")
QUANTUM = ("stationary", "box", "quantum_oscillator", "packet")
DT = 0.1


def initial(name, a):
    zero = torch.zeros_like(a)
    if name == "double":
        return torch.stack((a, a / 2, zero, zero), -1)
    if name == "gravity":
        radius = 1 + a
        return torch.stack((radius, zero, zero, radius.rsqrt()), -1)
    return torch.stack((a, zero), -1)


def field(name, t, z):
    if name == "gravity":
        q, v = z.chunk(2, -1)
        return torch.cat((v, -q / q.norm(dim=-1, keepdim=True) ** 3), -1)
    if name == "double":
        q, r, u, v = z.unbind(-1)
        c, s = (q - r).cos(), (q - r).sin()
        b = -r.sin() + s * u.square()
        acc = (-2 * q.sin() - s * v.square() - c * b) / (2 - c * c)
        return torch.stack((u, v, acc, b - c * acc), -1)
    q, v = z.unbind(-1)
    force = -q
    if name == "pendulum":
        force = -q.sin()
    elif name == "duffing":
        force = force - q**3
    elif name == "damped":
        force = force - 0.2 * v
    elif name == "driven":
        force = force + 0.3 * math.cos(2 * t)
    elif name != "harmonic":
        raise ValueError(name)
    return torch.stack((v, force), -1)


def invariants(name, z, dt=DT):
    extra = {}
    power = None
    if name == "double":
        q, r, u, v = z.unbind(-1)
        e = u * u + 0.5 * v * v + u * v * (q - r).cos() - 2 * q.cos() - r.cos()
    elif name == "gravity":
        q, v = z.chunk(2, -1)
        e = 0.5 * v.square().sum(-1) - 1 / q.norm(dim=-1)
        l = q[..., 0] * v[..., 1] - q[..., 1] * v[..., 0]
        extra["angular_drift"] = (l - l[:, :1]).abs().mean().item()
    else:
        q, v = z.unbind(-1)
        e = 0.5 * (v * v + q * q)
        if name == "pendulum":
            e = 0.5 * v * v + 1 - q.cos()
        if name == "duffing":
            e = e + 0.25 * q**4
        if name == "damped":
            power = -0.2 * v * v
        if name == "driven":
            power = 0.3 * v * (2 * dt * torch.arange(v.size(1), dtype=v.dtype)).cos()
    delta = e[:, 1:] - e[:, :1]
    if power is not None:
        delta = delta - (0.5 * dt * (power[:, 1:] + power[:, :-1])).cumsum(1)
    return dict(balance_mae=delta.abs().mean().item(), **extra)


def integrate(name, a, steps=32, method="rk4", substeps=1, dt=DT):
    """Include initial state. Midpoint step doubling is independent of the RK4 control."""
    h = dt / substeps
    z = initial(name, a)
    out = [z]

    def mid(t, z, h):
        return z + h * field(name, t + h / 2, z + h / 2 * field(name, t, z))

    for i in range(steps * substeps):
        t = i * h
        if method == "reference":
            # Two successive Richardson cancellations for a nonsymmetric second-order method.
            values = []
            for n in (1, 2, 4):
                x = z
                for j in range(n):
                    x = mid(t + j * h / n, x, h / n)
                values.append(x)
            coarse = (4 * values[1] - values[0]) / 3
            fine = (4 * values[2] - values[1]) / 3
            z = (8 * fine - coarse) / 7
        elif method == "euler":
            z = z + h * field(name, t, z)
        elif method == "verlet" and name in ("pendulum", "duffing", "harmonic", "gravity"):
            q, v = z.chunk(2, -1)
            v = v + h / 2 * field(name, t, z).chunk(2, -1)[1]
            q = q + h * v
            v = v + h / 2 * field(name, t + h, torch.cat((q, v), -1)).chunk(2, -1)[1]
            z = torch.cat((q, v), -1)
        elif method == "rk4":
            k1 = field(name, t, z)
            k2 = field(name, t + h / 2, z + h / 2 * k1)
            k3 = field(name, t + h / 2, z + h / 2 * k2)
            k4 = field(name, t + h, z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        else:
            raise ValueError(method)
        if (i + 1) % substeps == 0:
            out.append(z)
    return torch.stack(out, 1)


def reference(name, a, steps=32, dt=DT, substeps=4):
    t = dt * torch.arange(steps + 1, dtype=a.dtype)
    if name in ("pendulum", "duffing", "double"):
        return integrate(name, a, steps, "reference", substeps, dt)
    a = a[:, None]
    if name == "gravity":
        r = a + 1
        angle = t * r**-1.5
        return torch.stack(
            (r * angle.cos(), r * angle.sin(), -angle.sin() / r.sqrt(), angle.cos() / r.sqrt()),
            -1,
        )
    if name == "damped":
        w = math.sqrt(0.99)
        scale = a * (-0.1 * t).exp()
        return torch.stack(
            (scale * ((w * t).cos() + 0.1 / w * (w * t).sin()), -scale * (w * t).sin() / w), -1
        )
    if name in ("harmonic", "driven"):
        p = 0.1 if name == "driven" else 0.0
        return torch.stack(
            ((a + p) * t.cos() - p * (2 * t).cos(), -(a + p) * t.sin() + 2 * p * (2 * t).sin()),
            -1,
        )
    raise ValueError(name)


def grid(name, n):
    extent = math.pi if name == "box" else 2 * math.pi
    start = 0.0
    if name in ("quantum_oscillator", "packet"):
        start, extent = -10.0, 20.0
    dx = extent / n
    return start + dx * torch.arange(n + int(name == "box"), dtype=torch.float64), dx


def solution(name, a, n=64, t=0.4):
    """Exact field at one time, axis 0 indexes a family of initial conditions."""
    x, _ = grid(name, n)
    a = a[:, None]
    if name == "heat":
        return a * x.sin() * math.exp(-t)
    if name == "wave":
        return a * x.sin() * math.cos(t)
    if name == "heat2d":
        return a[..., None] * x.sin()[:, None] * x.cos() * math.exp(-2 * t)
    if name == "burgers":
        b = 0.5 * a * math.exp(-0.1 * t)
        return 0.2 * b * x.sin() / (1 + b * x.cos())
    if name == "stationary":
        return torch.exp(1j * (x - (0.5 + a) * t)) / math.sqrt(2 * math.pi)
    if name == "box":
        return (
            math.sqrt(2 / math.pi)
            * (
                x.sin() * torch.exp(-0.5j * torch.full_like(a, t))
                + a * (2 * x).sin() * torch.exp(-2j * torch.full_like(a, t))
            )
            / (1 + a * a).sqrt()
        )
    if name == "quantum_oscillator":
        return (
            math.pi ** (-0.25)
            * (-x * x / 2).exp()
            * (1 + math.sqrt(2) * a * x * torch.exp(-1j * torch.full_like(a, t)))
            * torch.exp(-0.5j * torch.full_like(a, t))
            / (1 + a * a).sqrt()
        )
    if name == "packet":
        return (
            math.pi ** (-0.25)
            * (1 + 1j * t) ** (-0.5)
            * torch.exp(-((x - a * t) ** 2) / (2 * (1 + 1j * t)) + 1j * a * (x - 0.5 * a * t))
        )
    raise ValueError(name)


def finite_difference(name, a, n=64, t=0.4):
    """Independent spatial discretization with RK4 time stepping."""
    x, h = grid(name, n)
    y = solution(name, a, n, 0.0)
    if t == 0:
        return y
    if t < 0:
        raise ValueError("expected nonnegative time")
    count = math.ceil(t / (0.2 * h * h))
    dt = t / count
    v = (
        a[:, None]
        if name == "stationary"
        else x * x / 2
        if name == "quantum_oscillator"
        else 0.0
    )
    if name == "wave":
        y = torch.stack((y, torch.zeros_like(y)))

    def lap(u, axis=-1):
        return (u.roll(1, axis) - 2 * u + u.roll(-1, axis)) / h**2

    def rhs(u):
        if name == "wave":
            return torch.stack((u[1], lap(u[0])))
        if name == "burgers":
            return 0.1 * lap(u) - (u.roll(-1, -1) ** 2 - u.roll(1, -1) ** 2) / (4 * h)
        if name in QUANTUM:
            result = 1j * (lap(u) / 2 - v * u)
            if name == "box":
                result[:, [0, -1]] = 0
            return result
        return lap(u) + (lap(u, -2) if name == "heat2d" else 0.0)

    for _ in range(count):
        k1 = rhs(y)
        k2 = rhs(y + dt * k1 / 2)
        k3 = rhs(y + dt * k2 / 2)
        k4 = rhs(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return y[0] if name == "wave" else y


def errors(name, y, target):
    extra = {}
    if name in QUANTUM:
        _, dx = grid(name, y.size(-1) - int(name == "box"))
        overlap = (y.conj() * target).sum(-1, keepdim=True)
        y = y * torch.polar(torch.ones_like(overlap.real), overlap.angle())
        extra["norm_error"] = (dx * y.abs().square().sum(-1) - 1).abs().mean().item()
        if name == "stationary":
            # H=-Dxx/2+a, E=1/2+a. The constant potential cancels.
            second = (y.roll(1, -1) - 2 * y + y.roll(-1, -1)) / dx**2
            extra["eigen_residual_rms"] = ((second + y) / 2).abs().square().mean().sqrt().item()
        if name == "box":
            extra["boundary"] = y[:, [0, -1]].abs().max().item()
    if name in CLASSICAL:
        extra.update(invariants(name, y))
        extra["initial_mae"] = (y[:, 0] - target[:, 0]).abs().mean().item()
        extra["final_rmse"] = (y[:, -1] - target[:, -1]).square().mean().sqrt().item()
        if name == "harmonic":
            angle = (
                torch.view_as_complex(y.contiguous())
                * torch.view_as_complex(target.contiguous()).conj()
            ).angle()
            extra["phase_mae"] = angle.abs().mean().item()
    err = (y - target).abs()
    return dict(
        rmse=err.square().mean().sqrt().item(),
        mae=err.mean().item(),
        relative_l2=(err.norm() / target.norm()).item(),
        **extra,
    )


def benchmark(name, seed=7, steps=100):
    torch.manual_seed(seed)
    a = torch.cat(
        [
            torch.linspace(lo, hi, n, dtype=torch.float64)
            for lo, hi, n in [(0.2, 0.9, 24), (0.23, 0.87, 8), (1.05, 1.35, 8)]
        ]
    )
    start = time.perf_counter()
    classical = name in CLASSICAL
    truth = reference(name, a) if classical else solution(name, a)
    costs = {"reference": time.perf_counter() - start}
    refinement = {}
    controls = ["euler", "rk4"] if classical else ["finite_difference"]
    if name in ("harmonic", "duffing", "pendulum", "gravity"):
        controls.append("verlet")
    if name in ("duffing", "pendulum", "double"):
        refinement["max_change_4_to_8"] = (
            (reference(name, a, substeps=8) - truth).abs().max().item()
        )
    if not classical:
        for n in (32, 64):
            err = (finite_difference(name, a[24:], n) - solution(name, a[24:], n)).abs()
            refinement[str(n)] = err.square().mean().sqrt().item()
    target = torch.view_as_real(truth) if truth.is_complex() else truth
    flat = target.flatten(1)
    preds = {}
    for method in controls:
        start = time.perf_counter()
        preds[method] = (
            integrate(name, a[24:], method=method)
            if classical
            else finite_difference(name, a[24:])
        )
        costs[method] = time.perf_counter() - start
    for method in ("linear", "cubic", "neural"):
        start = time.perf_counter()
        if method == "neural":
            model = smooth_mlp(1, flat.size(1), 24).double()
            opt = torch.optim.Adam(model.parameters(), lr=0.01)
            for _ in range(steps):
                loss = (model(a[:24, None]) - flat[:24]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            pred = model(a[24:, None]).detach()
        else:
            X = torch.stack([a**j for j in range(2 if method == "linear" else 4)], 1)
            pred = X[24:] @ torch.linalg.lstsq(X[:24], flat[:24], driver="gels").solution
        pred = pred.reshape_as(target[24:])
        preds[method] = torch.view_as_complex(pred.contiguous()) if truth.is_complex() else pred
        costs[method] = time.perf_counter() - start
    report = {
        "seconds": costs,
        "refinement": refinement,
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    for split, index in [("interpolation", slice(0, 8)), ("extrapolation", slice(8, 16))]:
        report[split] = {
            method: errors(name, y[index], truth[24:][index]) for method, y in preds.items()
        }
        if classical:
            report[split]["reference"] = invariants(name, truth[24:][index])
    return report


def divergence(steps=1000):
    """High-energy paired starts. Descriptive statistics, no ergodicity assumption."""
    a = torch.linspace(2.4, 2.8, 8, dtype=torch.float64)
    coarse = integrate("double", a, steps, "rk4", 2, 0.05)
    fine = integrate("double", a, steps, "rk4", 4, 0.05)

    def summary(z):
        return dict(
            mean_cos=z[..., 0].cos().mean().item(),
            mean_speed=z[..., 2].abs().mean().item(),
            **invariants("double", z),
        )

    return {
        "first_second_rmse": (coarse[:, :21] - fine[:, :21]).square().mean().sqrt().item(),
        "last_second_rmse": (coarse[:, -21:] - fine[:, -21:]).square().mean().sqrt().item(),
        "coarse": summary(coarse),
        "fine": summary(fine),
    }


def suite(seed=7, steps=100):
    return {
        "seed": seed,
        "steps": steps,
        "systems": {
            name: benchmark(name, seed, steps) for name in CLASSICAL + FIELDS + QUANTUM
        },
        "double_sensitivity": divergence(),
    }
