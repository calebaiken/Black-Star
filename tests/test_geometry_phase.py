"""Analytic circular-clock and nonconservative fixtures."""

import math

import pytest
import torch

from blackstar.geometry.dynamics import (
    OSCILLATORS,
    ActionAngle,
    learned_energy,
    methods,
    objective,
    predict_segment,
    transition,
)
from blackstar.geometry.maps import map_diagnostics
from blackstar.geometry.phase import MIN_RADIUS, circular, diagnostics, phase_loss
from blackstar.guidance.mechanics import balance, classical, energy
from blackstar.guidance.phase import parts, trajectory


def test_legacy_decomposition_and_unwrapped_frequency():
    truth = trajectory(0.7, 5, 180, 0.12)
    pred = trajectory(1.2, 5, 180, 0.17)
    m = diagnostics(pred, truth, 0.1)
    expected = parts(pred[:, 1:], truth[:, 1:])
    assert m["radial_mse"].mean().item() == pytest.approx(expected["radial_mse"])
    assert m["angular_mse"].mean().item() == pytest.approx(expected["phase_mse"])
    torch.testing.assert_close(
        m["radial_mse"] + m["angular_mse"], (pred[:, 1:] - truth[:, 1:]).square().mean((1, 2))
    )
    assert m["phase_drift"].tolist() == pytest.approx([9.0] * 5)
    assert m["frequency_error"].tolist() == pytest.approx([0.5] * 5)
    assert m["phase_coverage"].min() == 1
    assert m["circular_mse"].min() > 0


def test_missing_angles_and_finite_gradients():
    pred = torch.zeros(3, 8, 2, dtype=torch.float64, requires_grad=True)
    truth = trajectory(1.0, 3, 7, 0.1)
    truth[1] *= 0
    truth[2] *= MIN_RADIUS / 2
    m = diagnostics(pred, truth, 0.1)
    assert m["phase_coverage"].sum() == 0
    assert m["phase_drift"].isnan().all()
    assert m["frequency_error"].isnan().all()
    assert m["circular_mse"][0] == 4
    assert m["circular_mse"][1:].isnan().all()
    phase_loss(pred, truth).backward()
    assert pred.grad.isfinite().all()
    assert phase_loss(truth * 0, truth * 0) == 0


def test_cut_and_alias_screen():
    xy = torch.tensor([[-1.0, 0.001], [-1.0, -0.001]])
    assert circular(xy, xy.flip(0))[2].max() < 5e-6
    alias = trajectory(1.0, 3, 4, 1.9)
    metrics = diagnostics(alias, trajectory(1.0, 3, 4, 0.1), 0.1)
    assert metrics["winding_resolved"].sum() == 0
    assert metrics["phase_drift"].isnan().all()
    with pytest.raises(ValueError):
        diagnostics(alias, alias, math.nan)
    with pytest.raises(ValueError):
        phase_loss(alias, alias[0])


@pytest.mark.parametrize("system,method", [(s, m) for s in OSCILLATORS for m in methods(s)])
def test_multi_step_parameter_gradients_and_domains(system, method):
    torch.manual_seed(424)
    net = transition(system, method).double()
    assert 500 <= sum(p.numel() for p in net.parameters()) <= 10000
    start = torch.tensor([[0.0, 0.0], [0.2, 0.1], [-1.05, 0.2]], dtype=torch.float64)
    time = start[:, 0:1] + 0.52
    h = 0.1
    target = [start]
    for i in range(4):
        target.append(classical(system, "rk4", time + i * h, target[-1], h))
    path = predict_segment(net, time, start, h, 4)
    loss = objective(system, method, time, path, torch.stack(target, 1), h, 0.2)
    loss.backward()
    grads = [p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(g.isfinite().all() for g in grads) and any(g.norm() > 0 for g in grads)
    latent = learned_energy(net, path)
    if method in ("data", "phase", "balance"):
        assert latent is None
    else:
        assert latent.shape == (3, 5) and latent.isfinite().all()


@pytest.mark.parametrize("method", ["action", "symplectic", "symplectic_phase", "action_phase"])
def test_canonical_reversibility_and_symplecticity(method):
    torch.manual_seed(144)
    net = transition("harmonic", method).double()
    z = torch.tensor([[0.0, 0.0], [1.0, -0.04], [-0.8, 1.4]], dtype=torch.float64)

    def step(state):
        return net(torch.zeros_like(state[:, 0:1]), state, 0.15)

    checks = map_diagnostics(step, z, autonomous_reversible_system=True)
    assert max(x.max() for x in checks.values()) < 1e-12
    if isinstance(net, ActionAngle):
        torch.testing.assert_close(energy("harmonic", step(z)), energy("harmonic", z))
        torch.testing.assert_close(learned_energy(net, step(z)), learned_energy(net, z))
        # Fixed radius says nothing about the speed of rotation.
        assert (step(z) - classical("harmonic", "rk4", z[:, :1] * 0, z, 0.15)).norm() > 0.1


def test_action_unit_frequency_and_no_global_chart_claim():
    net = ActionAngle("harmonic").double()
    with torch.no_grad():
        for p in net.parameters():
            p.zero_()
        net.net[-1].bias.fill_(1)
        path = trajectory(1.32, 7, 4, 0.31)
        torch.testing.assert_close(
            net(torch.zeros_like(path[:, :-1, :1]), path[:, :-1], 0.31), path[:, 1:]
        )
    for invalid in ["pendulum", "duffing", "damped", "driven", "gravity"]:
        with pytest.raises(ValueError):
            transition(invalid, "action")
    with pytest.raises(ValueError):
        ActionAngle("pendulum")


@pytest.mark.parametrize("system", ["damped", "driven"])
def test_source_balance_and_incorrect_closed_claim(system):
    state = torch.tensor([[0.47, 0.91]], dtype=torch.float64)
    start = state[:, 0:1] * 0
    h = 0.002
    out = classical(system, "rk4", start, state, h)
    assert balance(system, start, state, out, h).abs().max() < 1e-8
    assert (energy(system, out) - energy(system, state)).abs().max() > 1e-4
    with pytest.raises(ValueError):
        transition(system, "symplectic_phase")
