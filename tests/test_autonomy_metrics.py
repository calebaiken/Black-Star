import random
from pathlib import Path

import pytest
import torch

from blackstar.autonomy import metrics, metrics_score, stereo
from blackstar.autonomy.metrics_data import panel
from blackstar.composition.physics_data import decode_array
from blackstar.geometry.connection import gaussian
from blackstar.geometry.records import read
from blackstar.geometry.riemannian import MetricMechanics

PLAN = read(Path("configs/autonomy_metrics.json"))
R = PLAN["radius"]


@pytest.fixture
def coordinate():
    q = torch.tensor([[0.5, 0.2], [-0.4, 0.7]], dtype=torch.double)
    u = torch.tensor([[0.15, 0.3], [0.6, -0.7]], dtype=torch.double)
    return q, u


@pytest.mark.parametrize("sign", [1, -1])
def test_overlapping_stereographic_charts(coordinate, sign):
    q, u = coordinate
    x, v, a = stereo.lift(q, u, R, sign, stereo.exact_acceleration(q, u))
    torch.testing.assert_close(a, -x * v.square().sum(1, keepdim=True) / R**2)
    actual = stereo.local(x, v, R, sign)
    torch.testing.assert_close(actual, coordinate)
    q2, u2 = stereo.local(x, v, R, -sign)
    j = stereo.transition(q)
    torch.testing.assert_close(j @ u.unsqueeze(-1), u2.unsqueeze(-1))
    torch.testing.assert_close(stereo.exact_metric(q, R), j.mT @ stereo.exact_metric(q2, R) @ j)
    torch.testing.assert_close(stereo.lift(q2, u2, R, -sign), (x, v))
    mechanics = MetricMechanics(lambda t: stereo.exact_metric(t[None], R)[0])
    for t, w in zip(q, u, strict=True):
        expected = mechanics.acceleration(t, w)
        torch.testing.assert_close(expected, stereo.exact_acceleration(t, w))
        assert abs(gaussian(mechanics, t) - 1 / R**2) < 1e-12


@pytest.mark.parametrize("kind", stereo.FIELDS)
def test_learning_through_metric_derivatives(coordinate, kind):
    torch.manual_seed(12)
    metric = metrics.build(PLAN, kind).double()
    q, u = coordinate
    g, gamma = stereo.connection(metric, q)
    assert torch.linalg.eigvalsh(g).min() >= PLAN["epsilon"]
    local = MetricMechanics(lambda t: metric(t[None])[0])
    expected = torch.stack([local.christoffel(t) for t in q])
    torch.testing.assert_close(gamma, expected, atol=1e-11, rtol=1e-11)
    loss = stereo.intrinsic(metric, kind, q, u)[0].square().sum()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in metric.parameters())
    assert metric.field[0].weight.grad.norm() > 0


def test_refinement_and_chart_failure(coordinate):
    q, u = coordinate
    x, v = stereo.lift(q, u, R, 1)
    initial = torch.cat((x, v), -1)
    exact = metrics_score.rollout(PLAN, "exact", None, initial, 32, 1)[0]
    errors = []
    for n in (8, 16, 32):
        paths = []
        for sign in (1, -1):
            y, failed = metrics_score.rollout(PLAN, "supplied", None, initial, n, sign)
            assert not failed.any()
            paths.append(y)
        errors.append(max((z - exact[:, :: 32 // n]).abs().max() for z in paths))
    assert errors[0] > 12 * errors[1] and errors[1] > 12 * errors[2]
    with pytest.raises(ValueError):
        stereo.local(x, x, R, 1)
    with pytest.raises(ValueError):
        stereo.local(torch.tensor([[0.0, 0.0, -R]], dtype=torch.double), x * 0.0, R, 1)
    with pytest.raises(ValueError):
        stereo.transition(q * 0.0)
    _, failed = metrics_score.rollout(
        {**PLAN, "max_coordinates": 0.2}, "supplied", None, initial, 4, 1
    )
    assert failed.all()


def test_reference_draw_tangent_control_and_ambient_projection():
    row, y, audit = panel(PLAN, PLAN["stages"]["smoke"], random.Random(823), "id", set())
    assert audit["analytic_max"] < 1e-9 and audit["refinement_max"] < 1e-9
    x = decode_array(row["initial"])
    expected = decode_array(y["states"])
    computed = metrics_score.rollout(PLAN, "exact", None, x, 4, 1)[0]
    torch.testing.assert_close(computed, expected, rtol=1e-12, atol=1e-12)
    net = metrics.build(PLAN, "ambient").double()
    projected = metrics_score.rollout(PLAN, "projected", net, x, 4, 1)[0]
    pos, speed = projected.chunk(2, -1)
    assert (pos.norm(dim=-1) - R).abs().max() < 1e-12
    assert (pos * speed).sum(-1).abs().max() < 1e-12
