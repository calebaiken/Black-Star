"""Intrinsic operations for S¹ or S² inside a Euclidean ambient space.

Coordinates are real column components, radius is a length and angle is in radians.
All operations act at one point. Tangent data carry their ambient base point.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .charts import Chart
from .riemannian import _metric
from .tensors import compatible, real, threshold


@dataclass(frozen=True)
class Tangent:
    base: Tensor
    vector: Tensor


@dataclass(frozen=True)
class Round:
    """Sphere of the given intrinsic dimension. Validate any supplied tangent on use."""

    dimension: int
    radius: float = 1.0

    def __post_init__(self):
        if type(self.dimension) is not int or self.dimension not in (1, 2):
            raise ValueError("expected S1 or S2")
        if type(self.radius) not in (float, int) or not 1e-6 <= self.radius <= 1e6:
            raise ValueError("unsupported radius")

    def check(self, x: Tensor):
        real(x, (self.dimension + 1,))
        if abs(x.norm() / self.radius - 1) > 4 * threshold(x):
            raise ValueError("point off the declared sphere")

    def tangent(self, x: Tensor, v: Tensor) -> Tangent:
        self.check(x)
        real(v, x.shape)
        compatible(x, v)
        length = v.norm()
        if not torch.isfinite(length) or abs((x / self.radius).dot(v)) > (
            4 * threshold(v) * length
        ):
            raise ValueError("invalid tangent vector")
        return Tangent(x, v)

    def _require(self, x: Tensor, u: Tangent):
        self.check(x)
        if not isinstance(u, Tangent):
            raise TypeError("tangent with a base point required")
        self.tangent(u.base, u.vector)
        compatible(x, u.base)
        if not torch.equal(x, u.base):
            raise ValueError("tangent at a different base point")
        return u.vector

    def project(self, x: Tensor, ambient: Tensor) -> Tangent:
        """Orthogonal tangent projection. Do not silently project user-supplied tangents."""
        self.check(x)
        real(ambient, x.shape)
        compatible(x, ambient)
        # Cross twice to avoid cancellation between two nearly parallel vectors.
        normal = x / x.norm()
        if self.dimension == 1:
            axis = torch.stack((-normal[1], normal[0]))
            v = axis.dot(ambient) * axis
        else:
            v = torch.linalg.cross(normal, torch.linalg.cross(ambient, normal))
        return self.tangent(x, v)

    def distance(self, x: Tensor, y: Tensor):
        """Shortest arc length, defined at antipodes although its gradient is not."""
        self.check(x)
        self.check(y)
        compatible(x, y)
        return 2 * self.radius * torch.atan2((x - y).norm(), (x + y).norm())

    def log(self, x: Tensor, y: Tensor) -> Tangent:
        """Unique shortest initial velocity to y in unit time, away from the cut locus."""
        distance = self.distance(x, y)
        guard = 8 * math.sqrt(torch.finfo(x.dtype).eps)
        if (x + y).norm() <= self.radius * guard:
            raise ValueError("ambiguous or ill-conditioned logarithm at the cut locus")
        v = self.project(x, y - x).vector
        if distance < self.radius * guard:
            # θ/sin(θ) = 1 + chord²/6 + O(chord⁴).
            return self.tangent(x, v * (1 + (x - y).square().sum() / (6 * self.radius**2)))
        return self.tangent(x, distance * (v / v.norm()))

    def advance(self, u: Tangent, h: float) -> Tangent:
        """Exact free geodesic, with the velocity parallel-transported along it."""
        if not isinstance(u, Tangent) or type(h) not in (float, int) or not math.isfinite(h):
            raise ValueError("a tangent and finite duration are required")
        x = u.base
        v = self._require(x, u)
        rate2 = v.dot(v) / self.radius**2
        square = (rate2 * h) * h
        if not torch.isfinite(square) or square > 1e8:
            raise ValueError("unresolved rotation")
        if square < 1e-6:
            # Avoid differentiating a square root at zero speed.
            c = 1 + square * (-0.5 + square * (1 / 24 - square / 720))
            sinc = 1 + square * (-1 / 6 + square * (1 / 120 - square / 5040))
        else:
            angle = square.sqrt()
            c, sinc = angle.cos(), angle.sin() / angle
        return self.tangent(c * x + h * sinc * v, c * v - h * sinc * rate2 * x)

    def exp(self, x: Tensor, u: Tangent):
        self._require(x, u)
        return self.advance(u, 1.0).base

    def retract(self, x: Tensor, u: Tangent):
        """First-order retraction R(x+u)/‖x+u‖, turning by atan(‖u‖/R)."""
        v = self._require(x, u)
        y = x + v
        z = self.radius * (y / y.norm())
        self.check(z)
        return z

    def chart(self, patch: int = 0):
        return RoundChart(self, patch)


@dataclass(frozen=True)
class RoundChart:
    """Overlapping charts. Switch frames through an ambient point and its tangent vector."""

    manifold: Round
    patch: int = 0

    def __post_init__(self):
        if (
            not isinstance(self.manifold, Round)
            or type(self.patch) is not int
            or self.patch not in range(self.manifold.dimension + 1)
        ):
            raise ValueError("invalid patch")

    def _local(self, q):
        real(q, (self.manifold.dimension,))
        if self.manifold.dimension == 1:
            if not abs(q[0]) < math.pi - threshold(q):
                raise ValueError("outside open circle chart")
            return None
        chart = Chart("sphere", self.manifold.radius)
        chart.check(q)
        _metric(chart.metric(q).value, q)
        return chart

    def _frame(self, z, reverse=False):
        if self.manifold.dimension == 1:
            return z if self.patch == 0 else -z
        # Cyclic permutations of axes give proper, right-handed orthonormal frames.
        return z.roll(-self.patch if reverse else self.patch, 0)

    def embed(self, q: Tensor):
        chart = self._local(q)
        if chart is None:
            point = self.manifold.radius * torch.stack((q[0].cos(), q[0].sin()))
        else:
            point = chart.embed(q)
        return self._frame(point)

    def coordinates(self, x: Tensor):
        self.manifold.check(x)
        point = self._frame(x, True)
        if self.manifold.dimension == 1:
            q = torch.atan2(point[1], point[0]).view(1)
        else:
            q = Chart("sphere", self.manifold.radius).coordinates(point)
        self._local(q)
        return q

    def jacobian(self, q: Tensor):
        chart = self._local(q)
        if chart is None:
            j = self.manifold.radius * torch.stack((-q.sin(), q.cos()))
        else:
            j = chart.jacobian(q)
        return self._frame(j)

    def metric(self, q: Tensor):
        chart = self._local(q)
        if chart is None:
            return q.new_tensor([[self.manifold.radius**2]])
        return chart.metric(q).value

    def push(self, q: Tensor, v: Tensor) -> Tangent:
        x = self.embed(q)
        real(v, q.shape)
        compatible(q, v)
        return self.manifold.tangent(x, self.jacobian(q) @ v)

    def pull(self, u: Tangent) -> tuple[Tensor, Tensor]:
        if not isinstance(u, Tangent):
            raise TypeError("expected a tangent")
        v = self.manifold._require(u.base, u)
        q = self.coordinates(u.base)
        j = self.jacobian(q)
        coordinates = torch.linalg.solve(self.metric(q), j.T @ v)
        real(coordinates, q.shape)
        if (j @ coordinates - v).norm() > 8 * threshold(q) * v.norm():
            raise ValueError("unresolved chart transition")
        return q, coordinates

    def transition(self, target: RoundChart, q: Tensor) -> Tensor:
        """Jacobian ∂q'/∂q on the chart overlap. Velocities transform with this matrix."""
        if not isinstance(target, RoundChart) or self.manifold != target.manifold:
            raise ValueError("different manifolds")
        x = self.embed(q)
        z = target.coordinates(x)
        return torch.linalg.solve(target.metric(z), target.jacobian(z).T @ self.jacobian(q))
