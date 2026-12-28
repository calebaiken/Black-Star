"""Free isotropic SO(3) rotor. Left-trivialized velocities, radians and unit inertia."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from .tensors import compatible, real, threshold


def check_rotation(r):
    real(r, (3, 3))
    identity = torch.eye(3, dtype=r.dtype, device=r.device)
    if (r.T @ r - identity).abs().max() > 8 * threshold(r) or torch.linalg.det(r) <= 0:
        raise ValueError("expected a proper orthogonal matrix")


def hat(x):
    real(x, (3,))
    a, b, c = x
    zero = a * 0
    return torch.stack((zero, -c, b, c, zero, -a, -b, a, zero)).reshape(3, 3)


def exponential(v):
    real(v, (3,))
    if v.norm() > 64:
        raise ValueError("rotation beyond the local numerical budget")
    # The matrix exponential is regular at zero, including its first derivative.
    result = torch.matrix_exp(hat(v))
    check_rotation(result)
    return result


def _axis_angle(r):
    check_rotation(r)
    skew = (r - r.T) / 2
    axis = torch.stack([skew[2, 1], skew[0, 2], skew[1, 0]])
    angle = torch.atan2(axis.norm(), (r.trace() - 1) / 2)
    return axis, angle


def logarithm(r):
    """Unique principal rotation vector. Reject near-pi axes with unresolved sign."""
    axis, angle = _axis_angle(r)
    guard = 8 * math.sqrt(torch.finfo(r.dtype).eps)
    if math.pi - angle <= guard:
        raise ValueError("rotation logarithm at the cut locus")
    if angle < guard:
        return axis * (1 + axis.square().sum() / 6)
    return axis * angle / axis.norm()


def distance(r, s):
    check_rotation(r)
    check_rotation(s)
    compatible(r, s)
    return _axis_angle(r.T @ s)[1]


@dataclass(frozen=True, eq=False)
class Rotor:
    """A tangent represented by its base R and a body-frame vector w, dR=R hat(w)."""

    base: Tensor
    omega: Tensor

    def __post_init__(self):
        check_rotation(self.base)
        real(self.omega, (3,))
        compatible(self.base, self.omega)

    def advance(self, h):
        if type(h) not in (float, int) or not math.isfinite(h):
            raise ValueError("finite duration required")
        return Rotor(self.base @ exponential(h * self.omega), self.omega)

    def transport(self, field, h):
        if not isinstance(field, Rotor):
            raise TypeError("expected a based rotation tangent")
        compatible(self.base, field.base)
        if not torch.equal(self.base, field.base):
            raise ValueError("different rotation base points")
        end = self.advance(h)
        return Rotor(end.base, exponential(-0.5 * h * self.omega) @ field.omega)
