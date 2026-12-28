"""Schrödinger diagnostics in units hbar=m=1, including the time-dependent residual."""

import torch

from ..benchmarks import QUANTUM, finite_difference, grid, solution
from .spectral import order, rmse, wavenumbers


def extension(name, psi):
    if name == "box":
        return torch.cat((psi, -psi[..., 1:-1].flip(-1)), dim=-1)
    return psi


def spectral(name, a, n, t, steps=None):
    """Periodic Fourier propagation and symmetric splitting for the quadratic potential."""
    x, dx = grid(name, n)
    start = solution(name, a, n, 0.0)
    psi = extension(name, start)
    k = wavenumbers(psi.size(-1), dx * psi.size(-1))
    if name == "quantum_oscillator":
        dt = t / (steps or n)
        potential = torch.exp(-0.25j * dt * x * x)
        kinetic = torch.exp(-0.5j * dt * k * k)
        for _ in range(steps or n):
            psi = potential * torch.fft.ifft(kinetic * torch.fft.fft(potential * psi))
    else:
        phase = k.square() / 2 + (a[:, None] if name == "stationary" else 0.0)
        psi = torch.fft.ifft(torch.exp(-1j * phase * t) * torch.fft.fft(psi))
    return psi[:, : start.size(1)]


def hamiltonian(name, a, psi):
    x, dx = grid(name, psi.size(-1) - int(name == "box"))
    extended = extension(name, psi)
    k = wavenumbers(extended.size(-1), dx * extended.size(-1))
    kinetic = torch.fft.ifft(k.square() / 2 * torch.fft.fft(extended))[:, : len(x)]
    potential = (
        a[:, None]
        if name == "stationary"
        else x.square() / 2
        if name == "quantum_oscillator"
        else 0.0
    )
    return kinetic + psi * potential


def exact_energy(name, a):
    if name == "stationary":
        return 0.5 + a
    if name == "box":
        return (0.5 + 2 * a * a) / (1 + a * a)
    if name == "quantum_oscillator":
        return 0.5 + a * a / (1 + a * a)
    if name == "packet":
        return 0.25 + 0.5 * a * a
    raise ValueError("unknown quantum case")


def diagnostics(name, a, psi, truth, time_derivative):
    _, dx = grid(name, psi.size(-1) - int(name == "box"))

    def integral(values):
        if name == "box":
            return torch.trapezoid(values, dx=dx, dim=-1)
        return dx * values.sum(-1)

    mass = integral(psi.abs().square())
    target_mass = integral(truth.abs().square())
    if (mass <= 0).any() or (target_mass <= 0).any():
        raise ValueError("fidelity undefined for a zero state")
    fid = integral(psi.conj() * truth).abs().square() / (mass * target_mass)
    op = hamiltonian(name, a, psi)
    energy = integral(psi.conj() * op) / mass
    residual = 1j * time_derivative - op
    if name == "box":
        residual = residual[:, 1:-1]
    record = {
        "norm_error": (mass - 1).abs().mean().item(),
        "fidelity": fid.clamp(0, 1).mean().item(),
        "fidelity_roundoff_excess": (fid - 1).clamp_min(0).max().item(),
        "state_rmse": rmse(psi, truth),
        "energy_expectation": energy.real.tolist(),
        "energy_mae": (energy.real - exact_energy(name, a)).abs().mean().item(),
        "imaginary_energy_max": energy.imag.abs().max().item(),
        "pde_rms": residual.abs().square().mean().sqrt().item(),
    }
    if name == "box":
        record["boundary_max"] = psi[:, [0, -1]].abs().max().item()
    return record


def quantum_study(cfg):
    a = torch.tensor(cfg["amplitudes"], dtype=torch.float64)
    t = cfg["time"]
    delta = 1e-5
    result = {}
    for name in QUANTUM:
        rows = []
        for n in cfg["grids"]:
            truth = solution(name, a, n, t)
            item = {"grid": n}
            for method, solver in (
                ("analytic", solution),
                ("spectral", spectral),
                ("fd", finite_difference),
            ):
                psi = solver(name, a, n, t)
                # Actual independent snapshots at t +/- delta, including discretization error.
                derivative = (solver(name, a, n, t + delta) - solver(name, a, n, t - delta)) / (
                    2 * delta
                )
                record = diagnostics(name, a, psi, truth, derivative)
                if rows:
                    record["state_order"] = order(
                        rows[-1][method]["state_rmse"], record["state_rmse"]
                    )
                item[method] = record
            rows.append(item)
        result[name] = {
            "energy_reference": exact_energy(name, a).tolist(),
            "grids": rows,
            "time_delta": delta,
        }
    n = 128
    truth = solution("quantum_oscillator", a, n, t)
    result["strang_time_refinement"] = {
        str(steps): rmse(spectral("quantum_oscillator", a, n, t, steps), truth)
        for steps in (8, 16, 32, 64, 128)
    }
    return result
