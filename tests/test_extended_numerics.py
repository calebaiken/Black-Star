import math

import pytest
import torch

from blackstar.benchmarks import FIELDS, QUANTUM, solution
from blackstar.benchmarks_v2.chaos import angular_error, horizons
from blackstar.benchmarks_v2.quantum import diagnostics, spectral
from blackstar.benchmarks_v2.spectral import evolve, linear, rmse


@pytest.mark.parametrize("name", FIELDS)
def test_spectral_against_exact(name):
    a = torch.tensor([0.45, 0.8], dtype=torch.float64)
    start = solution(name, a, 64, 0.0)
    expected = solution(name, a, 64, 0.4)
    observed = (
        evolve(name, start, 0.1, 0.4, True) if name == "burgers" else linear(name, start, 0.4)
    )
    assert rmse(observed, expected) < 1e-9


@pytest.mark.parametrize("name", QUANTUM)
def test_quantum_units_phase_and_fidelity(name):
    a = torch.tensor([0.5, 1.1], dtype=torch.float64)
    exact = solution(name, a, 128, 0.4)
    dt = 1e-5
    deriv = (solution(name, a, 128, 0.4 + dt) - solution(name, a, 128, 0.4 - dt)) / (2 * dt)
    stats = diagnostics(name, a, -1j * exact, exact, -1j * deriv)
    assert stats["norm_error"] < 1e-12 and abs(stats["fidelity"] - 1) < 1e-12
    assert stats["energy_mae"] < 1e-10 and stats["state_rmse"] > 0.1
    assert stats["pde_rms"] < 1e-7
    approx = spectral(name, a, 128, 0.4)
    assert rmse(approx, exact) < 1e-6


def test_angular_horizon_handles_wrapping_and_censoring():
    z = torch.zeros(2, 4, 4, dtype=torch.float64)
    a = z.clone()
    a[0, 1, :2] = 2 * math.pi
    a[0, 2, :2] = 0.2
    a[..., 2:] = 50.0
    err = angular_error(a, z)
    assert err[0, 1] < 1e-14
    stats = horizons(err, 0.1, 0.25)
    assert stats["first_crossing"] == [0.5, None] and stats["censored"] == 1
    assert stats["capped_mean"] == 0.625


def test_pinn_control_and_reload(tmp_path):
    from blackstar.benchmarks_v2.pinn import control, fit

    assert max(control().values()) < 1e-8
    record = fit(tmp_path / "check", "combined", 7, iterations=2)
    assert record["closure_calls"] == len(record["gradient_cosine_per_closure"])
    assert set(record["evaluation"]) == {"interpolation", "extrapolation", "long"}
