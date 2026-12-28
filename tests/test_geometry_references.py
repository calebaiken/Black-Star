"""Convergence, signs and conservation checks independent of learned weights."""

import math

import pytest
import torch

from blackstar.geometry.data import by_size, starts
from blackstar.geometry.dynamics import OSCILLATORS
from blackstar.geometry.measure import (
    accuracy,
    clock_metrics,
    particle_map,
    particle_metrics,
    symmetry,
)
from blackstar.geometry.particles import spring_force
from blackstar.geometry.records import configuration, locked
from blackstar.geometry.reference import (
    clocks,
    development_controls,
    exact_clock,
    pack,
    particle_path,
    springs,
    unpack,
)

pytest.importorskip("scipy")


@pytest.mark.parametrize("system", OSCILLATORS)
def test_analytic_clocks_and_refinement(system):
    plan = configuration()
    rows = locked("smoke_test")["ood"]["oscillator"]
    t, z = starts(system, rows, 4)
    ref = clocks(plan, system, t, z, 48)
    assert ref.checks["analytic_max"] < 1e-9 and ref.checks["tightening_max"] < 1e-7
    err = ref.checks["max_coordinate_errors"]
    assert 8 < err["rk4"] / err["rk4_half"] < 28
    if system in ("driven", "damped"):
        fine = exact_clock(system, t, z, 0.05, 96)
        a, b = [clock_metrics(system, t, x, x, h) for x, h in [(ref.path, 0.1), (fine, 0.05)]]
        assert b["work_balance_mae"].mean() < 0.35 * a["work_balance_mae"].mean()
        assert a["work_balance_mae"].mean() < 0.02 * a["true_energy_drift"].mean()
        assert "symplectic_defect" not in a
    else:
        assert ref.checks["true_energy_drift_max"] < 1e-10
        assert "work_balance_mae" not in clock_metrics(system, t, ref.path, ref.path, 0.1)


def test_pendulum_and_duffing_turning_points():
    time = torch.zeros(2, 1, dtype=torch.float64)
    state = torch.tensor([[0.0, 0.0], [1.1, 0.0]], dtype=torch.float64)
    for s in ("duffing", "pendulum"):
        path = exact_clock(s, time, state, 1e-4, 2)
        assert path[0].abs().max() == 0
        assert path[1, 0, 0].item() == pytest.approx(1.1)
        assert path[1, 1, 1].item() / 1e-4 == pytest.approx(
            -(1.1 + 1.1**3) if s == "duffing" else -math.sin(1.1)
        )
    with pytest.raises(ValueError):
        exact_clock("pendulum", time, state + torch.tensor([0.0, 2.0]), 0.1, 4)


def test_three_way_spring_checks():
    plan = configuration()
    h = plan["graph"]["dt"]
    sample = by_size(locked("smoke_test")["size"]["graph"])[8][1]
    torch.testing.assert_close(
        pack(*unpack(pack(sample.q, sample.p))), pack(sample.q, sample.p)
    )
    ref = springs(plan, sample, 40)
    err = ref.checks["max_coordinate_errors"]
    assert 3 < err["verlet"] / err["verlet_half"] < 5
    assert ref.checks["true_energy_drift_max"] < 1e-8
    assert ref.checks["angular_momentum_drift_max"] < 1e-8
    path = particle_path(sample, spring_force, h, 40)
    m = particle_metrics(sample, path, ref.path, step=particle_map(sample, spring_force, h))
    for field in (
        "symplectic_defect",
        "reversibility_rmse",
        "momentum_drift",
        "angular_momentum_drift",
    ):
        assert m[field].max() < 1e-10
    assert m["true_energy_drift"].min() > 1e-7
    for diag in symmetry(sample, None, h).values():
        assert max(d.max() for d in diag.values()) < 1e-10


def test_training_label_audit_and_failures():
    checks = development_controls(configuration(), locked("smoke_development"))
    assert max(value for row in checks.values() for value in row.values()) < 1e-7
    truth = torch.ones(1, 3, 2)
    estimate = truth.clone()
    estimate[:, 1:] = 0
    assert all(value.item() == 1 for value in accuracy(estimate, truth).values())
    with pytest.raises(ValueError):
        accuracy(estimate, truth + 1)
    with pytest.raises(FloatingPointError):
        accuracy(estimate, truth * math.nan)
