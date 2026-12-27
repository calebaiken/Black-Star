"""Local typed IR. Exact polynomial leaves reuse AXIOM's checked, ordered trees."""

from __future__ import annotations

import ast
import hashlib
import json
import re
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from ..composition.expressions import ROLES, Expr, Op, parse


def encode(record):
    return json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)


def identifier(record):
    return hashlib.sha256(encode(record).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Scalar:
    """Real scalar, represented as a polynomial quotient and original nonzero guards."""

    numerator: Expr
    denominator: Expr
    nonzero: tuple[Expr, ...]
    variables: tuple[str, ...]
    parameters: tuple[str, ...]

    def __post_init__(self):
        names = self.variables + self.parameters
        if len(set(names)) != len(names) or any(not re.fullmatch("[a-z]", n) for n in names):
            raise ValueError("distinct single-letter bindings required")
        for p in (self.numerator, self.denominator, *self.nonzero):
            if not isinstance(p, Expr) or not p.variables <= set(names):
                raise ValueError("unbound variable or parameter")
        if self.denominator.variables and self.denominator not in self.nonzero:
            raise ValueError("missing explicit denominator guard")
        if self.denominator.op is Op.NUMBER and not self.denominator.value:
            raise ZeroDivisionError("identically zero denominator")
        if not self.denominator.variables and not evaluate(self.denominator, {}):
            raise ZeroDivisionError("identically zero denominator")

    def record(self, canonical=False):
        def key(p):
            return p.key() if canonical else json.loads(p.serialize())[1]

        return [
            "scalar-1",
            self.variables,
            self.parameters,
            key(self.numerator),
            key(self.denominator),
            sorted(key(g) for g in self.nonzero),
        ]

    @property
    def structure_id(self):
        return identifier(self.record(True))

    def evaluate(self, bindings):
        if set(bindings) != set(self.variables + self.parameters):
            raise ValueError("missing or extra binding")
        env = {k: Fraction(v) for k, v in bindings.items()}
        if any(not evaluate(g, env) for g in self.nonzero):
            raise ZeroDivisionError("excluded by original domain")
        return evaluate(self.numerator, env) / evaluate(self.denominator, env)


def evaluate(p, env):
    if p.op is Op.NUMBER:
        return p.value
    if p.op is Op.VARIABLE:
        return env[p.value]
    a, b = (evaluate(c, env) for c in p.children)
    if p.op is Op.ADD:
        return a + b
    if p.op is Op.SUB:
        return a - b
    if p.op is Op.MUL:
        return a * b
    return a ** int(b)


def scalar(source, variables=("x", "y"), parameters=()):
    """Allowlisted arithmetic. Preserve every division guard, even under power zero."""
    if (
        type(source) is not str
        or len(source) > 256
        or not re.fullmatch(r"[a-z0-9 +*/()\-]+", source)
    ):
        raise ValueError("expected bounded ASCII arithmetic")
    try:
        tree = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("malformed arithmetic") from exc
    if sum(1 for _ in ast.walk(tree)) > 160:
        raise ValueError("syntax budget exceeded")
    one = Expr.number(1)

    def mul(a, b):
        return a if b == one else b if a == one else Expr.combine(Op.MUL, a, b)

    def visit(node, depth):
        if depth > 14:
            raise ValueError("depth budget exceeded")
        if isinstance(node, ast.Name):
            if node.id not in (*variables, *parameters):
                raise ValueError("unbound variable or parameter")
            return Expr.variable(node.id), one, []
        if isinstance(node, ast.Constant) and type(node.value) is int:
            return Expr.number(node.value), one, []
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            a, b, g = visit(node.operand, depth + 1)
            return mul(Expr.number(-1), a), b, g
        if not isinstance(node, ast.BinOp):
            raise TypeError("unsupported arithmetic")
        a, b, g = visit(node.left, depth + 1)
        if isinstance(node.op, ast.Pow):
            e = node.right
            if (
                not isinstance(e, ast.Constant)
                or type(e.value) is not int
                or not 0 <= e.value <= 24
            ):
                raise ValueError("bounded natural exponent required")
            power = lambda p: (
                one
                if not e.value or p == one
                else Expr.combine(Op.POWER, p, Expr.number(e.value))
            )
            return power(a), power(b), g
        c, d, h = visit(node.right, depth + 1)
        guards = g + h
        if isinstance(node.op, ast.Div):
            if c.op is Op.NUMBER and c.value == 0:
                raise ZeroDivisionError("division by zero")
            return mul(a, d), mul(b, c), guards + [c]
        if isinstance(node.op, ast.Mult):
            return mul(a, c), mul(b, d), guards
        op = {ast.Add: Op.ADD, ast.Sub: Op.SUB}.get(type(node.op))
        if op is None:
            raise ValueError("unsupported operator")
        return Expr.combine(op, mul(a, d), mul(b, c)), mul(b, d), guards

    n, d, guards = visit(tree, 1)
    if d.variables:
        guards.append(d)
    return Scalar(n, d, tuple(dict.fromkeys(guards)), tuple(variables), tuple(parameters))


def tree_stats(expr):
    counts = Counter()

    def visit(p):
        if p.op in ROLES:
            counts[p.op.value] += 1
        for c in p.children:
            visit(c)

    visit(expr)
    return {"nodes": expr.size, "depth": expr.depth, "operators": dict(counts)}


@dataclass(frozen=True)
class Sequence:
    values: tuple[int, ...]

    def __post_init__(self):
        if not 1 <= len(self.values) <= 129 or any(type(n) is not int for n in self.values):
            raise ValueError("bounded exact integer sequence required")


@dataclass(frozen=True)
class Parts:
    """One color of partition parts in a finite interval, with per-size multiplicity cap."""

    low: int
    high: int
    modulus: int = 1
    residues: tuple[int, ...] = (0,)
    cap: int | None = None

    def __post_init__(self):
        if not all(type(n) is int for n in (self.low, self.high, self.modulus)) or not (
            1 <= self.low <= self.high <= 24 and 1 <= self.modulus <= 24
        ):
            raise ValueError("invalid part interval or modulus")
        if (
            not self.residues
            or tuple(sorted(set(self.residues))) != self.residues
            or any(type(r) is not int or not 0 <= r < self.modulus for r in self.residues)
        ):
            raise ValueError("invalid residue set")
        if self.cap is not None and (type(self.cap) is not int or not 1 <= self.cap <= 24):
            raise ValueError("invalid multiplicity cap")

    def sizes(self):
        return tuple(
            n for n in range(self.low, self.high + 1) if n % self.modulus in self.residues
        )


BASIS = ((2, 0), (3, 0), (4, 0), (0, 2), (0, 3), (0, 4), (1, 1), (2, 1), (1, 2), (2, 2))
LIMIT = {"A": 12, "B": len(BASIS)}


@dataclass(frozen=True)
class Candidate:
    """Signed 1-based indices. Positive A indices are denominator factors."""

    domain: str
    terms: tuple[int, ...]

    def __post_init__(self):
        if (
            self.domain not in LIMIT
            or type(self.terms) is not tuple
            or not 1 <= len(self.terms) <= 3
        ):
            raise ValueError("invalid grammar")
        if any(type(i) is not int or not 1 <= abs(i) <= LIMIT[self.domain] for i in self.terms):
            raise ValueError("invalid atom")
        ids = list(map(abs, self.terms))
        if self.terms[0] < 0 or ids != sorted(set(ids)):
            raise ValueError("noncanonical or repeated atom")

    @property
    def structure_id(self):
        return identifier(["conjecture-1", self.domain, self.terms])

    def polynomial(self):
        if self.domain != "B":
            raise ValueError("expected polynomial invariant")
        atoms = []
        for t in self.terms:
            i, j = BASIS[abs(t) - 1]
            factors = [f"{v}**{e}" if e > 1 else v for v, e in zip("xy", (i, j)) if e]
            atoms.append(("-" if t < 0 else "+") + "*".join(factors))
        return parse("".join(atoms).lstrip("+"))

    def euler_product(self):
        """Numerator and unit denominator trees in the formal indeterminate q."""
        if self.domain != "A":
            raise ValueError("expected formal Euler product")

        def factors(sizes):
            return parse("*".join(f"(1-q**{i})" for i in sizes) or "1")

        return factors(-i for i in self.terms if i < 0), factors(i for i in self.terms if i > 0)

    def statistics(self):
        if self.domain == "B":
            return tree_stats(self.polynomial())
        numerator, denominator = (tree_stats(p) for p in self.euler_product())
        operators = Counter(numerator["operators"])
        operators.update(denominator["operators"])
        operators["/"] += 1
        return {
            "nodes": 1 + numerator["nodes"] + denominator["nodes"],
            "depth": 1 + max(numerator["depth"], denominator["depth"]),
            "operators": dict(operators),
        }

    def render(self):
        if self.domain == "B":
            return self.polynomial().render()
        num = "*".join(f"(1-q^{abs(t)})" for t in self.terms if t < 0) or "1"
        den = "*".join(f"(1-q^{t})" for t in self.terms if t > 0)
        return f"({num})/({den})"


@dataclass(frozen=True)
class Equality:
    """Identity on the common explicitly specified real domain."""

    left: Scalar
    right: Scalar

    def __post_init__(self):
        if (self.left.variables, self.left.parameters) != (
            self.right.variables,
            self.right.parameters,
        ):
            raise ValueError("incompatible bindings")
