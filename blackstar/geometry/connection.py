"""Local differential geometry for trusted smooth fields in regular Riemannian charts."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from ..guidance.mechanics import rk4
from .charts import Chart
from .riemannian import MetricMechanics, _jacobian
from .round import Round, RoundChart
from .tensors import compatible, real


@dataclass(frozen=True, eq=False)
class Point:
    """A coordinate vector and its chart. Local operations require the same base and chart."""

    chart: Chart | RoundChart
    q: Tensor

    def __post_init__(self):
        if not isinstance(self.chart, (Chart, RoundChart)):
            raise TypeError("unknown local chart")
        self.mechanics.metric(self.q)
        self.chart.embed(self.q)

    @property
    def space(self):
        if isinstance(self.chart, RoundChart):
            return self.chart.manifold
        return Round(2, self.chart.radius) if self.chart.name == "sphere" else "plane"

    @property
    def mechanics(self):
        if isinstance(self.chart, Chart):
            return MetricMechanics(lambda q: self.chart.metric(q).value)
        return MetricMechanics(self.chart.metric)

    def require(self, other):
        if (
            not isinstance(other, Point)
            or self.chart != other.chart
            or not torch.equal(self.q, other.q)
        ):
            raise ValueError("components at a different base point or in a different chart")
        compatible(self.q, other.q)

    def transition(self, target):
        if not isinstance(target, (Chart, RoundChart)):
            raise TypeError("unsupported chart")
        point = Point(target, target.coordinates(self.chart.embed(self.q)))
        if self.space != point.space:
            raise ValueError("different manifolds")
        x, y = self.chart.jacobian(self.q), target.jacobian(point.q)
        matrix = torch.linalg.solve(point.mechanics.metric(point.q), y.T @ x)
        real(matrix, (len(self.q), len(self.q)))
        return point, matrix


@dataclass(frozen=True, eq=False)
class Vector:
    point: Point
    value: Tensor

    def __post_init__(self):
        if not isinstance(self.point, Point):
            raise TypeError("vector requires a point")
        real(self.value, self.point.q.shape)
        compatible(self.point.q, self.value)

    def lower(self):
        return Covector(self.point, self.point.mechanics.momentum(self.point.q, self.value))

    def to(self, chart):
        new, j = self.point.transition(chart)
        return Vector(new, j @ self.value)


@dataclass(frozen=True, eq=False)
class Covector:
    point: Point
    value: Tensor

    def __post_init__(self):
        if not isinstance(self.point, Point):
            raise TypeError("covector requires a point")
        real(self.value, self.point.q.shape)
        compatible(self.point.q, self.value)

    def pair(self, vector):
        if not isinstance(vector, Vector):
            raise TypeError("pairing requires a tangent vector")
        self.point.require(vector.point)
        return self.value.dot(vector.value)

    def raise_index(self):
        return Vector(self.point, self.point.mechanics.velocity(self.point.q, self.value))

    def to(self, chart):
        new, j = self.point.transition(chart)
        return Covector(new, torch.linalg.solve(j.T, self.value))


def covariant(direction: Vector, field, *, dual=False):
    """∇_X W or ∇_X α at one point. field returns local components in the same chart."""
    if not isinstance(direction, Vector) or not callable(field) or type(dual) is not bool:
        raise ValueError("expected a direction and local component field")
    point, x = direction.point, direction.value
    q = point.q
    w = field(q)
    real(w, q.shape)
    compatible(q, w)
    gamma = point.mechanics.christoffel(q)
    connection = gamma @ x
    partial = _jacobian(field, q) @ x
    return (
        Covector(point, partial - connection.T @ w)
        if dual
        else Vector(point, partial + connection @ w)
    )


def straight_transport(value, end: Point, steps=32):
    """Parallel transport along the straight coordinate segment. It need not be a geodesic."""
    if (
        not isinstance(value, (Vector, Covector))
        or not isinstance(end, Point)
        or type(steps) is not int
        or not 1 <= steps <= 256
        or value.point.chart != end.chart
    ):
        raise ValueError("require a bounded path in a single chart")
    start = value.point
    compatible(start.q, end.q)
    delta = end.q - start.q
    mechanics = start.mechanics
    dual = isinstance(value, Covector)

    def rhs(t, w):
        matrix = mechanics.christoffel(start.q + t * delta) @ delta
        return matrix.T @ w if dual else -matrix @ w

    w = value.value
    for i in range(steps):
        w = rk4(rhs, i / steps, w, 1 / steps)
    return type(value)(end, w)


def geodesic_transport(value, end: Point):
    """Exact transport along the unique shortest geodesic of the plane or round sphere."""
    if not isinstance(value, (Vector, Covector)) or not isinstance(end, Point):
        raise TypeError("a based vector or covector and an endpoint are required")
    start = value.point
    if start.space != end.space:
        raise ValueError("different spaces")
    compatible(start.q, end.q)
    if isinstance(value, Covector):
        return geodesic_transport(value.raise_index(), end).lower()
    ambient = start.chart.jacobian(start.q) @ value.value
    if isinstance(start.space, Round):
        x, y = start.chart.embed(start.q), end.chart.embed(end.q)
        start.space.log(x, y)  # reject cut locus before division
        ambient = ambient - 2 * ambient.dot(y) * (x + y) / (x + y).square().sum()
    j = end.chart.jacobian(end.q)
    result = torch.linalg.solve(end.mechanics.metric(end.q), j.T @ ambient)
    return Vector(end, result)


def compatibility(mechanics, q):
    """Return ∇_k g_ij (i,j,k) and torsion (i,j,k) in a coordinate frame."""
    g = mechanics.metric(q)
    gamma = mechanics.christoffel(q)
    connection = torch.einsum("mik,mj->ijk", gamma, g)
    return mechanics.derivative(q) - connection - connection.transpose(
        0, 1
    ), gamma - gamma.transpose(1, 2)


def riemann(mechanics, q):
    """R^i_{jkl} e_i = R(∂_k,∂_l)∂_j, positive sectional curvature on a round sphere."""
    if not isinstance(mechanics, MetricMechanics):
        raise TypeError("expected a local metric")
    mechanics.metric(q)
    if torch.is_inference_mode_enabled():
        raise ValueError("curvature requires derivatives")
    keep = torch.is_grad_enabled()
    with torch.enable_grad():
        gamma = mechanics.christoffel(q)
        d = _jacobian(mechanics.christoffel, q)
        product = torch.einsum("ikm,mjl->ijkl", gamma, gamma)
        result = d.transpose(-1, -2) - d + product - product.transpose(-1, -2)
        real(result, (len(q),) * 4)
    return result if keep else result.detach()


def gaussian(mechanics, q):
    g = mechanics.metric(q)
    if len(q) != 2:
        raise ValueError("Gaussian curvature requires two dimensions")
    value = g[0].dot(riemann(mechanics, q)[:, 1, 0, 1]) / torch.linalg.det(g)
    real(value, ())
    return value
