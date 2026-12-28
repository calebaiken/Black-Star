"""The optional array-based recount uses only the saved paths and fresh descriptors."""

import numpy as np
import pytest
import torch

from blackstar.geometry.data import by_size, starts
from blackstar.geometry.dynamics import OSCILLATORS
from blackstar.geometry.measure import clock_metrics, particle_metrics
from blackstar.geometry.particles import spring_force
from blackstar.geometry.records import locked
from blackstar.geometry.reference import exact_clock, particle_path
from examples.check_geometry_paths import (
    centered_force,
    errors,
    oscillator_grid,
    reference,
    spring_grid,
)
from examples.review_geometry import design


def test_separate_design_count():
    assert design()[1:] == (1448, 386)


def test_central_moment_force_and_complex_angular_momentum():
    rows = locked("smoke_test")["size"]["graph"]
    for n, (_, b) in by_size(rows).items():
        start, law = spring_grid([r for r in rows if len(r["q"]) == n])
        np.testing.assert_allclose(
            centered_force(b.q.numpy()), spring_force(b.q).numpy(), atol=1e-13
        )
        actual = particle_path(b, spring_force, 0.04, 12)
        truth = reference(start, law, 0.04, 12, 16)
        fields = particle_metrics(b, actual, torch.from_numpy(truth))
        for k, array in errors("graph", actual.numpy(), truth).items():
            np.testing.assert_allclose(array, fields[k].numpy(), atol=1e-12)


@pytest.mark.parametrize("name", OSCILLATORS)
def test_independent_stepping_and_phase(name):
    pytest.importorskip("scipy")
    rows = locked("smoke_test")["ood"]["oscillator"]
    initial, law = oscillator_grid(name, rows)
    t, z = starts(name, rows, 4)
    path = exact_clock(name, t, z, 0.1, 32)
    check = reference(initial, law, 0.1, 32, 16)
    np.testing.assert_allclose(path.numpy(), check, rtol=1e-8, atol=1e-8)
    prediction = path.clone()
    prediction[:, 1:, 0] += 0.01
    diagnostics = clock_metrics(name, t, prediction, path, 0.1)
    for k, array in errors(name, prediction.numpy(), path.numpy()).items():
        np.testing.assert_allclose(array, diagnostics[k].numpy(), atol=1e-11)


def test_analytic_angular_speed_recount():
    from blackstar.geometry.dynamics import ActionAngle
    from examples.audit_action_speed import predicted_metrics, speed

    torch.manual_seed(399)
    model = ActionAngle("harmonic").double()
    action = torch.tensor([0.0, 0.1, 0.91, 1.48], dtype=torch.float64, requires_grad=True)
    predicted = speed(model.state_dict(), action.detach().numpy())
    slope = torch.autograd.grad(model.hamiltonian(action[:, None]).sum(), action)[0]
    np.testing.assert_allclose(predicted, slope.numpy(), atol=1e-13, rtol=1e-13)
    exact = predicted_metrics(np.array([1.0, 0.75]))
    assert exact["phase_drift"][1] == pytest.approx(-4.8)
    assert all(metric[0] == 0 for metric in exact.values())
