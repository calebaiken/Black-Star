"""Small real tensors at a point. Components are unbatched in a declared basis."""

from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

Variance = Literal["up", "down"]
Basis = Literal["cartesian", "polar", "sphere"]


def real(value: Tensor, shape: tuple[int, ...]) -> None:
    if (
        not isinstance(value, Tensor)
        or value.shape != shape
        or value.dtype not in (torch.float64, torch.float32)
        or not torch.isfinite(value).all()
    ):
        raise ValueError(f"expected finite real FP32/64 components of shape {shape}")


def compatible(left: Tensor, right: Tensor) -> None:
    if left.dtype != right.dtype or left.device != right.device:
        raise ValueError("mixed devices or precision")


def dimension(basis: Basis, dim: int) -> None:
    if basis not in ("cartesian", "polar", "sphere") or dim not in (2, 3):
        raise ValueError("unsupported tangent space")
    if basis != "cartesian" and dim != 2:
        raise ValueError("polar and sphere charts are two-dimensional")


def threshold(x: Tensor) -> float:
    return 64 * torch.finfo(x.dtype).eps


@dataclass(frozen=True)
class Components:
    """Rank 0..4, up for contravariant, down for covariant. Scalars have no slots."""

    value: Tensor
    slots: tuple[Variance, ...] = ()
    basis: Basis = "cartesian"

    def __post_init__(self):
        if not isinstance(self.slots, tuple) or len(self.slots) > 4:
            raise ValueError("only tuples of at most four slots")
        if any(s not in ("up", "down") for s in self.slots):
            raise ValueError("unknown variance")
        if not isinstance(self.value, Tensor) or self.value.ndim != len(self.slots):
            raise ValueError("one component axis per slot")
        d = len(self.value) if self.slots else 2
        dimension(self.basis, d)
        real(self.value, (d,) * len(self.slots))

    @classmethod
    def vector(cls, x: Tensor, basis: Basis = "cartesian"):
        return cls(x, ("up",), basis)

    @classmethod
    def covector(cls, x: Tensor, basis: Basis = "cartesian"):
        return cls(x, ("down",), basis)

    def _slot(self, index: int) -> Variance:
        if type(index) is not int or not 0 <= index < len(self.slots):
            raise ValueError("slot out of bounds")
        return self.slots[index]

    def trace(self, i: int, j: int) -> "Components":
        if self._slot(i) == self._slot(j):
            raise ValueError("contract one upper with one lower slot")
        remaining = tuple(s for k, s in enumerate(self.slots) if k not in (i, j))
        return Components(self.value.diagonal(dim1=i, dim2=j).sum(-1), remaining, self.basis)

    def contract(self, other: "Components", i: int = 0, j: int = 0) -> "Components":
        if self._slot(i) == other._slot(j):
            raise ValueError("contract one upper with one lower slot")
        if self.basis != other.basis or len(self.value) != len(other.value):
            raise ValueError("different bases")
        compatible(self.value, other.value)
        slots = self.slots[:i] + self.slots[i + 1 :] + other.slots[:j] + other.slots[j + 1 :]
        if len(slots) > 4:
            raise ValueError("result exceeds rank limit")
        return Components(
            torch.tensordot(self.value, other.value, dims=([i], [j])), slots, self.basis
        )

    def transform(self, change: "Jacobian") -> "Components":
        """Transform tangent components with J = dx'/dx and dual components with J^-T."""
        if change.source != self.basis:
            raise ValueError("wrong source basis")
        x, matrix = self.value, change.matrix
        compatible(x, matrix)
        if self.slots and len(x) != len(matrix):
            raise ValueError("incompatible dimensions")
        dual = torch.linalg.inv(matrix).T if "down" in self.slots else None
        for index, kind in enumerate(self.slots):
            action = matrix if kind == "up" else dual
            x = torch.tensordot(action, x, dims=([1], [index])).movedim(0, index)
        return Components(x, self.slots, change.target)


@dataclass(frozen=True)
class Jacobian:
    """A local nonsingular change of basis within one manifold."""

    matrix: Tensor
    source: Basis
    target: Basis

    def __post_init__(self):
        if not isinstance(self.matrix, Tensor) or self.matrix.ndim != 2:
            raise ValueError("expected a matrix")
        n = len(self.matrix)
        dimension(self.source, n)
        dimension(self.target, n)
        if (self.source == "sphere") != (self.target == "sphere"):
            raise ValueError("sphere embedding has no square inverse")
        real(self.matrix, (n, n))
        s = torch.linalg.svdvals(self.matrix.detach())
        if s[-1] <= threshold(s) * s[0].clamp_min(1):
            raise ValueError("singular or ill-conditioned Jacobian")

    def inverse(self):
        return Jacobian(torch.linalg.inv(self.matrix), self.target, self.source)


def euclidean_metric(d: int, *, like: Tensor | None = None) -> Components:
    dimension("cartesian", d)
    identity = (
        torch.eye(d, dtype=torch.float64)
        if like is None
        else torch.eye(d, device=like.device, dtype=like.dtype)
    )
    return Components(identity, ("down", "down"))


def induced_metric(j: Tensor, ambient: Components, basis: Basis) -> Components:
    """Pullback J^T g J for a regular immersion from two parameters to R² or R³."""
    if ambient.slots != ("down", "down") or ambient.basis != "cartesian":
        raise ValueError("expected a Cartesian ambient metric")
    g = ambient.value
    n = len(g)
    real(j, (n, 2))
    compatible(j, g)
    if (basis == "sphere" and n != 3) or (basis == "polar" and n != 2):
        raise ValueError("wrong ambient dimension")
    if (
        not torch.allclose(g, g.T, atol=threshold(g), rtol=0)
        or torch.linalg.eigvalsh(g.detach()).min() <= 0
    ):
        raise ValueError("expected a positive symmetric metric")
    sv = torch.linalg.svdvals(j.detach())
    if sv[-1] <= threshold(j) * sv[0].clamp_min(1):
        raise ValueError("singular immersion")
    return Components(j.T @ g @ j, ("down", "down"), basis)
