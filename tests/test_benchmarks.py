import pytest
import torch

from blackstar.benchmarks import (
    CLASSICAL,
    FIELDS,
    QUANTUM,
    benchmark,
    errors,
    finite_difference,
    initial,
    integrate,
    invariants,
    reference,
    solution,
)

A = torch.tensor([0.45, 1.25], dtype=torch.double)


@pytest.mark.parametrize("name", CLASSICAL)
def test_time_refinement(name):
    truth = reference(name, A, steps=8)
    torch.testing.assert_close(truth[:, 0], initial(name, A))
    assert invariants(name, truth)["balance_mae"] < (
        0.001 if name in ("damped", "driven") else 1e-7
    )
    errors = [(integrate(name, A, 8, "rk4", n) - truth).norm() for n in (1, 2)]
    assert errors[1] < errors[0] / 8
    if name == "gravity":
        assert invariants(name, truth)["angular_drift"] < 1e-12


@pytest.mark.parametrize("name", FIELDS + QUANTUM)
def test_grid_refinement(name):
    discrepancies = []
    for n in (16, 32):
        true = solution(name, A, n)
        discrepancies.append(
            (true - finite_difference(name, A, n)).abs().square().mean().sqrt()
        )
    assert discrepancies[1] < discrepancies[0] / 2
    if name in QUANTUM:
        y = solution(name, A)
        score = errors(name, 1j * y, y)
        assert score["norm_error"] < 1e-8 and score["rmse"] < 1e-12
        if name == "box":
            assert score["boundary"] < 1e-14
        if name == "stationary":
            assert score["eigen_residual_rms"] < 0.001


def test_fit_control():
    result = benchmark("driven", steps=2)
    assert result["extrapolation"]["linear"]["rmse"] < 1e-12
    assert result["interpolation"]["neural"]["rmse"] > 0
