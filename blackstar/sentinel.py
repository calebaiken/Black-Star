"""Typed polynomial expressions over rationals with seven SI dimensions.

The parser accepts only a bounded grammar. Model text is never executed.
"""

import ast
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp


class DimensionError(ValueError):
    """Addition or equality would mix incompatible physical quantities."""


@dataclass(frozen=True)
class Dimension:
    # Exponents ordered as kg, m, s, A, K, mol, cd.
    powers: tuple[int, ...] = (0,) * 7

    def __post_init__(self):
        if len(self.powers) != 7 or not all(type(i) is int for i in self.powers):
            raise ValueError("expected seven integer SI exponents")

    def __mul__(self, other):
        return Dimension(tuple(a + b for a, b in zip(self.powers, other.powers)))

    def __pow__(self, n):
        return Dimension(tuple(a * n for a in self.powers))

    def __truediv__(self, other):
        return self * other**-1


ONE = Dimension()
MASS = Dimension((1, 0, 0, 0, 0, 0, 0))
LENGTH = Dimension((0, 1, 0, 0, 0, 0, 0))
TIME = Dimension((0, 0, 1, 0, 0, 0, 0))
VELOCITY = LENGTH / TIME
ENERGY = MASS * VELOCITY**2


@dataclass(frozen=True)
class Quantity:
    """A rational value expressed in coherent SI units."""

    value: Fraction
    dimension: Dimension

    def __post_init__(self):
        object.__setattr__(self, "value", Fraction(self.value))

    def __add__(self, other):
        if self.dimension != other.dimension:
            raise DimensionError("incompatible sum")
        return Quantity(self.value + other.value, self.dimension)

    def __mul__(self, other):
        return Quantity(self.value * other.value, self.dimension * other.dimension)

    def __truediv__(self, other):
        return Quantity(self.value / other.value, self.dimension / other.dimension)


@dataclass(frozen=True)
class Expression:
    value: sp.Expr
    dimension: Dimension
    degree: int
    terms: int


def parse(source: str, symbols: dict[str, Dimension]) -> Expression:
    """Build typed SymPy nodes with conservative bounds before expansion."""
    if not 0 < len(source) <= 256 or "#" in source or "\\" in source:
        raise ValueError("invalid expression text or length")
    try:
        tree = ast.parse(source.strip(), mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("invalid syntax") from exc
    if sum(1 for _ in ast.walk(tree)) > 80:
        raise ValueError("expression too large")

    def visit(node):
        if isinstance(node, ast.Name) and node.id in symbols:
            return Expression(sp.Symbol(node.id), symbols[node.id], 1, 1)
        if (
            isinstance(node, ast.Constant)
            and type(node.value) is int
            and abs(node.value) <= 10**9
        ):
            return Expression(sp.Integer(node.value), ONE, 0, 1)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            a = visit(node.operand)
            return Expression(-a.value, a.dimension, a.degree, a.terms)
        if type(node) is not ast.BinOp:
            raise ValueError("unsupported expression or undeclared symbol")
        a, b = visit(node.left), visit(node.right)
        op = node.op
        if isinstance(op, (ast.Add, ast.Sub)):
            if a.dimension != b.dimension:
                raise DimensionError("incompatible sum")
            degree, terms = max(a.degree, b.degree), a.terms + b.terms
            value = a.value + b.value if isinstance(op, ast.Add) else a.value - b.value
            dim = a.dimension
        elif isinstance(op, ast.Mult):
            degree, terms = a.degree + b.degree, a.terms * b.terms
            value, dim = a.value * b.value, a.dimension * b.dimension
        elif isinstance(op, ast.Div) and b.degree == 0 and b.value != 0:
            degree, terms = a.degree, a.terms
            value, dim = a.value / b.value, a.dimension / b.dimension
        elif isinstance(op, ast.Pow) and isinstance(node.right, ast.Constant):
            n = node.right.value
            if not 1 <= n <= 12:
                raise ValueError("power outside 1..12")
            degree, terms = max(a.degree, 1) * n, a.terms**n
            if degree > 24 or terms > 4096:
                raise ValueError("power too complex")
            value, dim = a.value**n, a.dimension**n
        else:
            raise ValueError("expected polynomial operations and nonzero constant divisors")
        if degree > 24 or terms > 4096:
            raise ValueError("polynomial too complex")
        return Expression(value, dim, degree, terms)

    return visit(tree.body)


def same_dimensions(lhs, rhs, symbols):
    return parse(lhs, symbols).dimension == parse(rhs, symbols).dimension


def equivalent(candidate, reference, symbols):
    """Exact identity under the declared dimensions, without assuming extra laws."""
    a, b = parse(candidate, symbols), parse(reference, symbols)
    return a.dimension == b.dimension and sp.expand(a.value - b.value) == 0
