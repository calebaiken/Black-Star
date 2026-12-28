"""Periodic Fourier and centered finite-difference controls. Real data [batch, grid]."""

import math

import torch

from ..benchmarks import FIELDS, finite_difference, solution


def wavenumbers(n, extent=2 * math.pi):
    return 2 * math.pi * torch.fft.fftfreq(n, d=extent / n, dtype=torch.float64)


def heat(field, nu, time):
    k = wavenumbers(field.size(-1))
    return torch.fft.ifft(torch.fft.fft(field) * torch.exp(-time * nu * k.square())).real


def linear(name, field, time):
    k = wavenumbers(field.size(-1))
    if name == "heat":
        return heat(field, 1.0, time)
    if name == "heat2d":
        k2 = k[:, None].square() + k.square()
        return torch.fft.ifft2(torch.fft.fft2(field) * torch.exp(-k2 * time)).real
    if name == "wave":
        # Unit wave speed, zero initial time derivative.
        return torch.fft.ifft(torch.fft.fft(field) * torch.cos(time * k)).real
    raise ValueError("unknown constant-coefficient equation")


def integrate(field, nu, time, steps, *, spectral, burgers=True):
    """RK4 on a fixed grid. Filter both the input and quadratic term before aliasing."""
    if field.ndim != 2 or steps < 1 or time <= 0:
        raise ValueError("expected batched real states and a positive time budget")
    n = field.size(-1)
    dx = 2 * math.pi / n
    k = wavenumbers(n)
    keep = k.abs() * 3 < n
    if spectral:
        if not burgers:
            return heat(field, nu, time)
        x = torch.fft.fft(field) * keep

        def f(v):
            u = torch.fft.ifft(v).real
            flux = 0.5j * k * torch.fft.fft(u.square()) * keep
            return -nu * k.square() * v - flux
    else:
        x = field

        def f(v):
            left, right = v.roll(1, -1), v.roll(-1, -1)
            change = nu * (left + right - 2 * v) / (dx * dx)
            if burgers:
                change = change - (right.square() - left.square()) / (4 * dx)
            return change

    dt = time / steps
    for _ in range(steps):
        a = f(x)
        b = f(x + dt * a / 2)
        c = f(x + dt * b / 2)
        d = f(x + dt * c)
        x = x + dt / 6 * (a + 2 * (b + c) + d)
    return torch.fft.ifft(x).real if spectral else x


def step_count(field, nu, time, spectral):
    """Conservative diffusion and advection limits for the supplied smooth controls."""
    n = field.size(-1)
    dx = 2 * math.pi / n
    scale = float(torch.as_tensor(nu).max())
    diffusion = scale * (n / 3) ** 2 / 1.5 if spectral else scale / (0.4 * dx**2)
    return max(1, math.ceil(time * max(diffusion, field.abs().max().item() / (0.4 * dx))))


def evolve(name, field, nu, time, spectral, substeps=1):
    if name not in ("heat", "burgers"):
        raise ValueError("only heat and viscous Burgers operators")
    return integrate(
        field,
        nu,
        time,
        step_count(field, nu, time, spectral) * substeps,
        spectral=spectral,
        burgers=name == "burgers",
    )


def rmse(actual, expected):
    return (actual - expected).abs().square().mean().sqrt().item()


def order(coarse, fine):
    return math.log2(coarse / fine) if min(coarse, fine) > 1e-13 else None


def field_study(cfg):
    amplitudes = torch.tensor(cfg["amplitudes"], dtype=torch.float64)
    t = cfg["time"]
    results = {}
    for name in FIELDS:
        rows = []
        previous = None
        for n in cfg["grids"]:
            exact = solution(name, amplitudes, n, t)
            init = solution(name, amplitudes, n, 0.0)
            fd = finite_difference(name, amplitudes, n, t)
            spectral = (
                evolve(name, init, 0.1, t, True) if name == "burgers" else linear(name, init, t)
            )
            item = {
                "grid": n,
                "fd_rmse": rmse(fd, exact),
                "spectral_rmse": rmse(spectral, exact),
            }
            if name == "burgers":
                refined = evolve(name, init, 0.1, t, True, substeps=2)
                item["time_refinement_rmse"] = rmse(refined, spectral)
            if previous is not None:
                aligned = spectral[..., ::2, ::2] if name == "heat2d" else spectral[..., ::2]
                item["grid_refinement_rmse"] = rmse(previous, aligned)
                for method in ("fd", "spectral"):
                    item[method + "_order"] = order(
                        rows[-1][method + "_rmse"], item[method + "_rmse"]
                    )
            rows.append(item)
            previous = spectral
        results[name] = rows
    return results
