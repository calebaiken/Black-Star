"""Positive orientation. Polar angle and longitude on (-pi,pi), colatitude on (0,pi)."""

import math
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from .tensors import Components, Jacobian, real, threshold


@dataclass(frozen=True)
class Chart:
    """Local coordinate chart with a fixed radius for the round sphere."""

    name: Literal["cartesian", "polar", "sphere"]
    radius: float = 1.0

    def __post_init__(self):
        if self.name not in ("cartesian", "polar", "sphere"):
            raise ValueError("unknown chart")
        if type(self.radius) not in (float, int) or not 1e-6 <= self.radius <= 1e6:
            raise ValueError("radius outside supported range")
        if self.name != "sphere" and self.radius != 1:
            raise ValueError("radius applies only to the sphere")

    def check(self, u: Tensor) -> None:
        real(u, (2,))
        if self.name == "cartesian":
            return
        guard = threshold(u)
        if not abs(u[1]) < math.pi - guard:
            raise ValueError("angle outside open branch")
        if self.name == "polar" and u[0] <= guard:
            raise ValueError("polar radius too close to zero")
        if self.name == "sphere" and not guard < u[0] < math.pi - guard:
            raise ValueError("colatitude outside regular sphere chart")

    def embed(self, u: Tensor) -> Tensor:
        self.check(u)
        if self.name == "cartesian":
            return u
        a, b = u
        xy = torch.stack([b.cos(), b.sin()])
        if self.name == "polar":
            return a * xy
        return self.radius * torch.cat([a.sin() * xy, a.cos().view(1)])

    def coordinates(self, point: Tensor) -> Tensor:
        real(point, (3 if self.name == "sphere" else 2,))
        if self.name == "cartesian":
            return point
        r = point[:2].norm()
        phi = torch.atan2(point[1], point[0])
        if self.name == "sphere":
            if abs(point.norm() / self.radius - 1) > threshold(point):
                raise ValueError("point off the declared sphere")
            r = torch.atan2(r, point[2])
        u = torch.stack([r, phi])
        self.check(u)
        return u

    def jacobian(self, u: Tensor) -> Tensor:
        """Ambient components by coordinate components. The sphere gives a 3 by 2 map."""
        self.check(u)
        if self.name == "cartesian":
            return torch.eye(2, dtype=u.dtype, device=u.device)
        a, b = u
        c, s = b.cos(), b.sin()
        if self.name == "polar":
            values = [c, -a * s, s, a * c]
        else:
            values = [a.cos() * c, -a.sin() * s, a.cos() * s, a.sin() * c, -a.sin(), a * 0]
        return self.radius * torch.stack(values).reshape(-1, 2)

    def to_cartesian(self, u: Tensor) -> Jacobian:
        if self.name == "sphere":
            raise ValueError("use the rectangular tangent map for the sphere")
        return Jacobian(self.jacobian(u), self.name, "cartesian")

    def metric(self, u: Tensor) -> Components:
        self.check(u)
        a = u[0]
        one = torch.ones_like(a)
        length = {"cartesian": one, "polar": a, "sphere": a.sin()}[self.name]
        metric = torch.diag(torch.stack([one, length.square()])) * self.radius**2
        return Components(metric, ("down", "down"), self.name)
