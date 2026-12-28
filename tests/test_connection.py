import math

import pytest
import torch

from blackstar.geometry.charts import Chart
from blackstar.geometry.connection import (
    Covector,
    Point,
    Vector,
    compatibility,
    covariant,
    gaussian,
    geodesic_transport,
    riemann,
    straight_transport,
)
from blackstar.geometry.riemannian import MetricMechanics
from blackstar.geometry.round import Round
from blackstar.geometry.surface import verify_curvature
from blackstar.sentinel_v3.types import Outcome


def real(*values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.mark.parametrize(
    ("chart", "q", "value"),
    [
        (Chart("cartesian"), real(-2, 3), 0),
        (Chart("polar"), real(0.8, -2.1), 0),
        (Chart("sphere", 1.7), real(0.7, 2.1), 1 / 1.7**2),
        (Round(2, 4).chart(2), real(1.9, -0.3), 1 / 16),
    ],
)
def test_curvature_sign_torsion_and_metric_compatibility(chart, q, value):
    source = Point(chart, q)
    m = source.mechanics
    for residual in compatibility(m, q):
        assert residual.abs().max() < 1e-12
    with torch.no_grad():
        assert abs(gaussian(m, q) - value) < 1e-12
    g = m.metric(q)
    r = torch.einsum("ia,ajkl->ijkl", g, riemann(m, q))
    expected = value * (torch.einsum("ik,jl->ijkl", g, g) - torch.einsum("il,jk->ijkl", g, g))
    torch.testing.assert_close(r, expected, atol=1e-11, rtol=1e-12)


def test_independent_symbolic_verification():
    for chart in ("cartesian", "polar", "sphere"):
        claim = "round" if chart == "sphere" else "flat"
        assert verify_curvature(chart, claim).outcome == Outcome.VERIFIED
        assert verify_curvature(chart, "unit").outcome == Outcome.CONTRADICTED
    assert verify_curvature("sphere", "negative").outcome == Outcome.CONTRADICTED
    assert verify_curvature("lorentz", "flat").outcome == Outcome.UNSUPPORTED
    assert verify_curvature("polar", "round").outcome == Outcome.UNSUPPORTED


def test_covariant_cartesian_constant_in_polar_and_duality():
    p = Point(Chart("polar"), real(1.4, -0.7))
    v = Vector(p, real(-1, 0.3))

    def ambient(q):
        r, t = q
        return torch.stack((t.cos(), -t.sin() / r))

    def dual(q):
        return p.mechanics.metric(q) @ ambient(q)

    assert covariant(v, ambient).value.abs().max() < 1e-13
    assert covariant(v, dual, dual=True).value.abs().max() < 1e-13
    # Covariant Leibniz rule tested for a nonconstant paired scalar.
    w = lambda q: q.sin()
    a = lambda q: q**2
    tangent = Vector(p, w(p.q))
    covector = Covector(p, a(p.q))
    got = covariant(v, a, dual=True).pair(tangent) + covector.pair(covariant(v, w))
    _, slope = torch.autograd.functional.jvp(lambda q: a(q).dot(w(q)), p.q, v.value)
    torch.testing.assert_close(got, slope)


@pytest.mark.parametrize(
    ("origin", "destination", "q"),
    [
        (Chart("polar"), Chart("cartesian"), real(0.9, -1.2)),
        (Round(1, 2).chart(0), Round(1, 2).chart(1), real(0.3)),
        (Round(2, 3).chart(0), Round(2, 3).chart(2), real(1.2, 0.9)),
    ],
)
def test_covector_transform_and_basepoint_tracking(origin, destination, q):
    point = Point(origin, q)
    u = Vector(point, q * 0.3)
    a = Covector(point, q + 1)
    torch.testing.assert_close(u.lower().raise_index().value, u.value)
    b, v = a.to(destination), u.to(destination)
    torch.testing.assert_close(b.pair(v), a.pair(u))
    torch.testing.assert_close(b.to(origin).value, a.value)
    torch.testing.assert_close(v.lower().value, u.lower().to(destination).value)
    with pytest.raises(ValueError):
        a.pair(v)
    with pytest.raises(ValueError):
        a.pair(Vector(Point(origin, q + 0.01), u.value))


def test_plane_transport_step_refinement_and_round_trip():
    chart = Chart("polar")
    a, b = Point(chart, real(0.8, -1.2)), Point(chart, real(1.6, 0.7))
    u = Vector(a, real(0.7, 0.1))
    reference = geodesic_transport(u, b)
    with torch.no_grad():
        errors = [
            (straight_transport(u, b, k).value - reference.value).norm() for k in (8, 16, 32)
        ]
        assert errors[0] > 12 * errors[1] and errors[1] > 12 * errors[2]
        cov = straight_transport(u.lower(), b, 32)
        torch.testing.assert_close(cov.value, reference.lower().value, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(u.value, geodesic_transport(reference, a).value)


def test_sphere_holonomy_and_cut_locus():
    # Three orthogonal great-circle edges enclose one eighth of the sphere.
    s = Round(2, 2)
    points = []
    for i, axis in enumerate(torch.eye(3, dtype=torch.double)):
        chart = s.chart(i)
        points.append(Point(chart, chart.coordinates(2 * axis)))
    p = points[0]
    u = Vector(p, real(1, 0))
    w = u
    for point in [*points[1:], p]:
        w = geodesic_transport(w, point)
    assert abs(w.lower().pair(u)) < 1e-12
    torch.testing.assert_close(w.lower().pair(w), u.lower().pair(u))
    chart = Round(1).chart()
    v = Vector(Point(chart, real(math.pi / 2)), real(0.2))
    with pytest.raises(ValueError, match="cut locus"):
        geodesic_transport(v, Point(chart, real(-math.pi / 2)))
    assert riemann(v.point.mechanics, v.point.q).abs().max() == 0
    with pytest.raises(ValueError):
        gaussian(v.point.mechanics, v.point.q)


def test_metric_scale_is_unidentifiable_from_connections():
    def g(q):
        return torch.stack((q[0].exp(), q[1].exp())).diag()

    original, scaled = MetricMechanics(g), MetricMechanics(lambda q: 5 * g(q))
    q = real(0.2, -0.3)
    assert not torch.equal(original.metric(q), scaled.metric(q))
    torch.testing.assert_close(original.christoffel(q), scaled.christoffel(q))
    with pytest.raises(ValueError):
        Point(Chart("polar"), real(0, 0))
    with pytest.raises(ValueError):
        Point(Round(2).chart(), real(1e-13, 0))
    with pytest.raises(ValueError):
        geodesic_transport(
            Vector(Point(Chart("polar"), real(1, 1)), q), Point(Round(2).chart(), real(1, 1))
        )
