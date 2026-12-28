"""Reference checks for real tangent spaces. All lengths are dimensionless."""

import json
import math

import pytest
import torch

from blackstar.geometry import (
    Chart,
    Components,
    Euclidean,
    Jacobian,
    euclidean_metric,
    induced_metric,
    rotation,
    verify_metric,
)
from blackstar.sentinel_v3.types import Outcome


def t(v):
    return torch.tensor(v, dtype=torch.float64)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("reflect", [True, False])
def test_action_laws(dim, reflect):
    axis = t([3, -1, 2]) if dim == 3 else None
    eye = Euclidean.identity(dim)
    x = t([[1, 8, 2], [3, -1, 9]])[:, :dim]
    first = rotation(t(0.23), axis)
    assert torch.det(first).item() == pytest.approx(1.0)
    if reflect:
        first[0] *= -1
    a = Euclidean(first, x[0])
    b = Euclidean(rotation(t(-0.2), axis), x[1])
    assert a.proper != reflect
    torch.testing.assert_close(eye.points(x), x)
    torch.testing.assert_close(a.inverse().points(a.points(x)), x)
    torch.testing.assert_close(a.compose(b).points(x), a.points(b.points(x)))
    torch.testing.assert_close(a.compose(a.inverse()).matrix, eye.matrix)
    torch.testing.assert_close(a.vectors(x), a.points(x) - a.translation)
    torch.testing.assert_close(a.tensor(Components.covector(x[0])).value, a.vectors(x[0]))
    torch.testing.assert_close(a.vectors(x).norm(dim=-1), x.norm(dim=-1))


def test_rotation_axis_and_grad():
    v = t([0, 0, 3])
    a = t(math.pi / 2).requires_grad_()
    r = rotation(a, v)
    torch.testing.assert_close(r @ t([1, 0, 0]), t([0, 1, 0]))
    torch.testing.assert_close(r @ v, v)
    torch.testing.assert_close(torch.autograd.grad(r[0, 0], a)[0], t(-1))


@pytest.mark.parametrize(
    "chart,form",
    [
        (Chart("cartesian"), "identity"),
        (Chart("polar"), "polar"),
        (Chart("sphere", 2.3), "round"),
    ],
)
def test_metric_agrees_with_embedding(chart, form):
    u = t([1.25, -0.31]).requires_grad_()
    r = chart.embed(u)
    torch.testing.assert_close(chart.coordinates(r), u)
    j = chart.jacobian(u)
    torch.testing.assert_close(torch.autograd.functional.jacobian(chart.embed, u), j)
    g = chart.metric(u)
    pullback = induced_metric(j, euclidean_metric(len(r)), chart.name)
    torch.testing.assert_close(pullback.value, g.value)
    v = Components.vector(t([-0.3, 0.8]), chart.name)
    torch.testing.assert_close(g.contract(v).contract(v).value, (j @ v.value).square().sum())
    if chart.name != "cartesian":
        assert torch.autograd.grad(g.value.sum(), u)[0][0] != 0
    report = verify_metric(chart.name, form)
    assert report.outcome == Outcome.VERIFIED
    assert json.loads(json.dumps(report.to_dict()))["version"] == "sentinel-3"


@pytest.mark.parametrize("form", ["inverse_round", "identity", "round_without_radius"])
def test_exact_scope(form):
    assert verify_metric("sphere", form).outcome == Outcome.CONTRADICTED
    assert verify_metric("polar", "identity").outcome == Outcome.CONTRADICTED
    for key in ("hyperbolic", "__import__('os')", "arbitrary"):
        assert verify_metric(key, "round").outcome == Outcome.UNSUPPORTED
        assert verify_metric("polar", key).outcome == Outcome.UNSUPPORTED
    assert verify_metric("sphere", "polar").outcome == Outcome.UNSUPPORTED


def test_nonorthogonal_change_of_basis_and_contractions():
    polar = Chart("polar")
    u = t([2.5, -0.4])
    j = polar.to_cartesian(u)
    v = Components.vector(t([2, 3]), "polar")
    w = Components.covector(t([1, -4]), "polar")
    scalar = v.contract(w)
    assert scalar.slots == () and scalar.value.item() == -10
    torch.testing.assert_close(v.transform(j).contract(w.transform(j)).value, scalar.value)
    torch.testing.assert_close(scalar.transform(j).value, scalar.value)
    torch.testing.assert_close(
        euclidean_metric(2).transform(j.inverse()).value, polar.metric(u).value
    )
    mixed = Components(t([[1, 2], [3, 4]]), ("up", "down"), "polar")
    torch.testing.assert_close(mixed.transform(j).trace(0, 1).value, t(5))
    torch.testing.assert_close(
        mixed.transform(j).contract(v.transform(j), 1, 0).value,
        mixed.contract(v, 1, 0).transform(j).value,
    )
    rank4 = Components(
        torch.arange(16, dtype=torch.float64).reshape(2, 2, 2, 2),
        ("up", "down", "down", "up"),
        "polar",
    )
    torch.testing.assert_close(rank4.transform(j).transform(j.inverse()).value, rank4.value)


@pytest.mark.parametrize(
    "bad",
    [
        lambda: Jacobian(t([[1, 2], [2, 4]]), "polar", "cartesian"),
        lambda: Jacobian(torch.eye(2), "sphere", "cartesian"),
        lambda: rotation(t(0), t([0, 0, 0])),
        lambda: Euclidean(2 * torch.eye(2), torch.zeros(2)),
        lambda: Euclidean(torch.eye(4), torch.zeros(4)),
        lambda: Chart("unknown"),
        lambda: Chart("sphere", 0),
        lambda: Chart("sphere").coordinates(t([0, 0, 1])),
        lambda: Chart("sphere").coordinates(t([1, 1, 0])),
        lambda: Chart("sphere").metric(t([math.pi, 0])),
        lambda: Chart("sphere").to_cartesian(t([1, 1])),
        lambda: Chart("polar").jacobian(t([-0.1, 1])),
        lambda: Chart("polar").embed(t([1, math.pi])),
        lambda: Chart("polar").coordinates(t([0, 0])),
        lambda: Chart("polar").coordinates(t([-1, 0])),
        lambda: Chart("polar").metric(t([math.nan, 0])),
        lambda: Components(t([1, 2]), ("velocity",)),
        lambda: Components.vector(t([1, 2])).contract(Components.vector(t([2, 3]))),
        lambda: Components.vector(t([1, 2]), "polar").contract(Components.covector(t([2, 3]))),
        lambda: Components(torch.ones(2, 2, 2, 2, 2), ("up",) * 5),
        lambda: Components.vector(torch.ones(2, dtype=torch.int64)),
        lambda: induced_metric(t([[1, 0], [0, 0]]), euclidean_metric(2), "polar"),
        lambda: induced_metric(
            torch.eye(2), Components(-torch.eye(2), ("down", "down")), "polar"
        ),
    ],
)
def test_invalid_domains(bad):
    with pytest.raises(ValueError):
        bad()
