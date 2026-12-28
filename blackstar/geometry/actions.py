"""Active Euclidean motions x -> R x + t. Batch point coordinates are stored as rows."""

from dataclasses import dataclass

import torch
from torch import Tensor

from .tensors import Components, Jacobian, compatible, dimension, real, threshold


def rotation(angle: Tensor, axis: Tensor | None = None) -> Tensor:
    """SO(2) or right-handed Rodrigues rotation in SO(3). Angles are radians."""
    real(angle, ())
    c, s = angle.cos(), angle.sin()
    if axis is None:
        return torch.stack([c, -s, s, c]).reshape(2, 2)
    real(axis, (3,))
    compatible(angle, axis)
    length = axis.norm()
    if not torch.isfinite(length) or length <= threshold(axis):
        raise ValueError("undefined axis")
    x, y, z = axis / length
    zero = x * 0
    k = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero]).reshape(3, 3)
    return torch.eye(3, device=k.device, dtype=k.dtype) + s * k + (1 - c) * (k @ k)


@dataclass(frozen=True)
class Euclidean:
    matrix: Tensor
    translation: Tensor

    def __post_init__(self):
        if not isinstance(self.matrix, Tensor) or self.matrix.ndim != 2:
            raise ValueError("expected matrix")
        n = len(self.matrix)
        dimension("cartesian", n)
        real(self.matrix, (n, n))
        real(self.translation, (n,))
        compatible(self.matrix, self.translation)
        eye = torch.eye(n, dtype=self.matrix.dtype, device=self.matrix.device)
        if not torch.allclose(self.matrix.T @ self.matrix, eye, atol=threshold(eye), rtol=0):
            raise ValueError("expected orthogonal matrix")

    @property
    def proper(self):
        return bool(torch.linalg.det(self.matrix) > 0)

    @classmethod
    def identity(cls, d: int, *, dtype=torch.float64):
        dimension("cartesian", d)
        return cls(torch.eye(d, dtype=dtype), torch.zeros(d, dtype=dtype))

    def vectors(self, v: Tensor) -> Tensor:
        if not isinstance(v, Tensor) or not v.ndim or v.shape[-1] != len(self.matrix):
            raise ValueError("wrong vector shape")
        compatible(self.matrix, v)
        real(v, tuple(v.shape))
        return v @ self.matrix.T

    def points(self, x: Tensor) -> Tensor:
        return self.vectors(x) + self.translation

    def tensor(self, components: Components) -> Components:
        return components.transform(Jacobian(self.matrix, "cartesian", "cartesian"))

    def compose(self, other: "Euclidean"):
        """self after other."""
        if self.matrix.shape != other.matrix.shape:
            raise ValueError("incompatible motions")
        compatible(self.matrix, other.matrix)
        return Euclidean(self.matrix @ other.matrix, self.points(other.translation))

    def inverse(self):
        return Euclidean(self.matrix.T, -(self.matrix.T @ self.translation))
