import math

import pytest
import torch

from blackstar.guidance.mechanics import (
    SYSTEMS,
    balance,
    classical,
    energy,
    evaluation_starts,
    rhs,
    size,
    training_data,
)
from blackstar.guidance.models import METHODS, Transition
from blackstar.guidance.objectives import Objective, correction, losses
from blackstar.guidance.reference import angle_summary, diagnostics, rollout


@pytest.mark.parametrize("system", SYSTEMS)
def test_starts_balances_projection_and_convergence(system):
    starts = evaluation_starts(system, 12)
    t, z = starts["extrapolation"]
    level = {
        "gravity": -0.5 / 1.75,
        "pendulum": 1 - math.cos(1.25),
        "duffing": 1.25**2 / 2 + 1.25**4 / 4,
    }.get(system, 1.25**2 / 2)
    assert (energy(system, z) - level).abs().max() < 2e-14
    path = rollout(lambda t, z, h: classical(system, "rk4", t, z, h), t, z, 0.025, 4)
    mid = classical(system, "rk4", t, z, 0.1)
    half = classical(system, "rk4", t, z, 0.05)
    doubled = classical(system, "rk4", t + 0.05, half, 0.05)
    assert (doubled - path[:, -1]).norm() * 8 < (mid - path[:, -1]).norm()
    assert balance(system, t, z, mid, 0.1).abs().max() < 4e-4
    result = diagnostics(system, t, path, path, 0.025, [1, 4])
    assert result["4"]["rmse"] == 0
    assert result["4"]["physical_balance_mae"] < 4e-5


@pytest.mark.parametrize("system", SYSTEMS)
def test_mechanical_gradients_and_symmetries(system):
    torch.manual_seed(7)
    t, z = evaluation_starts(system, 5)["interpolation"]
    y = classical(system, "rk4", t, z, 0.1)
    for name in METHODS:
        model = Transition(system, name, 8).double()
        pred = model(t, z, 0.1)
        assert pred.shape == z.shape
        errors = losses(system, t, z, pred, y, 0.1, scaled=name == "scaled")
        value, record = Objective(name, 0.2)(errors, model.parameters())
        value.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
        assert len(record["cosine"]) == 3
        assert all(v is None or -1 <= v <= 1 for v in record["cosine"].values())
        if name in ("force", "parity"):
            sign_time = t + torch.pi / 2 if system == "driven" else t
            torch.testing.assert_close(model(sign_time, -z, 0.1), -pred)
    if system == "gravity":
        q, v = z.chunk(2, -1)
        assert torch.allclose(rhs(system, t, z)[:, :2], v)
        assert (q * rhs(system, t, z)[:, 2:]).sum(-1).max() < 0


@pytest.mark.parametrize("system", SYSTEMS)
def test_phase_volume(system):
    d = size(system) // 2
    eye = torch.eye(d, dtype=torch.float64)
    omega = torch.kron(torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.double), eye)
    t, z = evaluation_starts(system, 1)["interpolation"]
    model = Transition(system, "symplectic", 8).double()
    jac = torch.autograd.functional.jacobian(lambda x: model(t, x[None], 0.1)[0], z[0])
    expected = omega * (math.exp(-0.02) if system == "damped" else 1)
    torch.testing.assert_close(jac.T @ omega @ jac, expected, atol=1e-12, rtol=1e-12)


def test_legacy_draws_and_zero_norm():
    cfg = {"steps": 2, "batch": 32, "dt": 0.1, "width": 24}
    t, x, y = training_data("harmonic", 7, cfg)
    torch.manual_seed(7)
    pred = Transition("harmonic", "data", 24)(t[0], x[0], 0.1)
    assert float((pred.detach() - y[0]).square().mean()) == pytest.approx(0.0027369752060621977)
    g = torch.tensor([1.0, 1.0])
    other = torch.tensor([2.0, -4.0])
    assert abs((g @ (other + correction(g, other) * g)).item()) < 1e-6
    assert correction(g, g) == 0
    assert angle_summary([{"cosine": {"a_b": None}}])["a_b"]["all"]["negative"] is None


def test_optional_adaptive_reference():
    pytest.importorskip("scipy")
    from blackstar.guidance.reference import adaptive

    t, z = evaluation_starts("harmonic", 4)["interpolation"]
    observed = adaptive("harmonic", t, z, 0.1, 10, 1e-11, 1e-13)[:, -1]
    q, v = z.unbind(1)
    expected = torch.stack(
        (q * math.cos(1) + v * math.sin(1), -q * math.sin(1) + v * math.cos(1)), 1
    )
    torch.testing.assert_close(observed, expected, rtol=1e-10, atol=1e-10)
