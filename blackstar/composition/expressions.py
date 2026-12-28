"""AXIOM's finite real polynomial language. No implicit multiplication or Python execution."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction


class Invalid(ValueError):
    """Ill-formed source or serialized record."""


class Unsupported(ValueError):
    """Outside the finite language, including exhaustion of a complexity bound."""


class Op(str, Enum):
    NUMBER = "num"
    VARIABLE = "var"
    ADD = "+"
    SUB = "-"
    MUL = "*"
    POWER = "**"


ROLES = {
    Op.ADD: ("summand", "summand"),
    Op.MUL: ("factor", "factor"),
    Op.SUB: ("minuend", "subtrahend"),
    Op.POWER: ("base", "exponent"),
}
OPS = {ast.Add: Op.ADD, ast.Sub: Op.SUB, ast.Mult: Op.MUL, ast.Pow: Op.POWER}


def _name(name):
    if type(name) is not str or not re.fullmatch("[a-z]", name):
        raise Unsupported("expected one lowercase variable")
    return name


@dataclass(frozen=True, slots=True)
class Expr:
    """Ordered tree. Literals are exact, powers have literal indices in 1..24."""

    op: Op
    value: str | Fraction | None = None
    children: tuple[Expr, ...] = ()
    size: int = field(init=False, repr=False)
    depth: int = field(init=False, repr=False)
    cost: int = field(init=False, repr=False)

    def __post_init__(self):
        if type(self.op) is not Op or type(self.children) is not tuple:
            raise Invalid("expected a typed operation and tuple of children")
        size = depth = cost = 1
        if self.op in ROLES:
            if (
                self.value is not None
                or len(self.children) != 2
                or any(type(x) is not Expr for x in self.children)
            ):
                raise Invalid("binary operator requires two expressions")
            left, right = self.children
            size += left.size + right.size
            depth += max(left.depth, right.depth)
            cost = left.cost + right.cost
            if self.op is Op.POWER:
                if (
                    right.op is not Op.NUMBER
                    or right.value.denominator != 1
                    or not 1 <= right.value <= 24
                ):
                    raise Unsupported("positive integer exponent in 1..24 required")
                cost = left.cost * int(right.value)
        elif self.children:
            raise Invalid("leaf has children")
        elif self.op is Op.VARIABLE:
            _name(self.value)
        else:
            if type(self.value) is not Fraction:
                raise Invalid("number must be a rational")
            if abs(self.value.numerator) > 10**9 or self.value.denominator > 10**6:
                raise Unsupported("rational literal too large")
        # Counting each occurrence, including repeated subtrees, bounds nested constant powers.
        if size > 63 or depth > 14 or cost > 64:
            raise Unsupported("tree budget exceeded")
        for name, value in (("size", size), ("depth", depth), ("cost", cost)):
            object.__setattr__(self, name, value)

    @classmethod
    def number(cls, n: int, d: int = 1):
        if type(n) is not int or type(d) is not int or d < 1:
            raise Invalid("expected integer numerator and positive integer denominator")
        return cls(Op.NUMBER, Fraction(n, d))

    @classmethod
    def variable(cls, name: str):
        return cls(Op.VARIABLE, name)

    @classmethod
    def combine(cls, op: Op, left: Expr, right: Expr):
        return cls(op, None, (left, right))

    @property
    def operands(self):
        return tuple(zip(ROLES.get(self.op, ()), self.children, strict=True))

    @property
    def variables(self) -> frozenset[str]:
        if self.op is Op.VARIABLE:
            return frozenset({self.value})
        return frozenset().union(*(x.variables for x in self.children))

    def rename(self, names: Mapping[str, str]) -> Expr:
        """Simultaneous renaming. Reject capture, including by an unchanged variable."""
        if not isinstance(names, Mapping) or not set(names) <= self.variables:
            raise Invalid("unknown source variable")
        if len({_name(names.get(x, x)) for x in self.variables}) != len(self.variables):
            raise Invalid("renaming identifies distinct variables")

        def visit(node):
            if node.op is Op.VARIABLE:
                return Expr.variable(names.get(node.value, node.value))
            if not node.children:
                return node
            return Expr.combine(node.op, *map(visit, node.children))

        return visit(self)

    def key(self, *, abstract=False) -> tuple:
        """Associative, commutative key for + and *. Subtraction and powers retain order."""
        op = self.op.value
        if self.op is Op.NUMBER:
            return (op,) if abstract else (op, self.value.numerator, self.value.denominator)
        if self.op is Op.VARIABLE:
            return (op,) if abstract else (op, self.value)
        children = [c.key(abstract=abstract) for c in self.children]
        if self.op in (Op.ADD, Op.MUL):
            children = sorted(k for c in children for k in (c[1:] if c[0] == op else [c]))
        return (op, *children)

    def render(self):
        """Fully parenthesize operators and fractional or negative literals."""
        if self.op is Op.NUMBER:
            q = self.value
            return str(q) if q >= 0 and q.denominator == 1 else f"({q})"
        if self.op is Op.VARIABLE:
            return self.value
        a, b = self.children
        return f"({a.render()}{self.op.value}{b.render()})"

    def serialize(self) -> str:
        def record(x):
            if x.op is Op.NUMBER:
                return ["num", x.value.numerator, x.value.denominator]
            if x.op is Op.VARIABLE:
                return ["var", x.value]
            return [x.op.value, *map(record, x.children)]

        return json.dumps(["axiom-poly-1", record(self)], separators=(",", ":"))

    @classmethod
    def deserialize(cls, text: str) -> Expr:
        if type(text) is not str or not text.isascii() or not 0 < len(text) <= 4096:
            raise Invalid("expected a bounded JSON string")
        try:
            obj = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise Invalid("invalid JSON") from exc
        if type(obj) is not list or len(obj) != 2 or obj[0] != "axiom-poly-1":
            raise Invalid("expected axiom-poly-1")

        def decode(row, depth):
            if depth > 14 or type(row) is not list or not row or type(row[0]) is not str:
                raise Invalid("invalid tree node")
            if row[0] == "num" and len(row) == 3:
                return cls.number(row[1], row[2])
            if row[0] == "var" and len(row) == 2:
                return cls.variable(row[1])
            if row[0] not in {op.value for op in ROLES} or len(row) != 3:
                raise Invalid("invalid operation or arity")
            return cls.combine(Op(row[0]), *(decode(c, depth + 1) for c in row[1:]))

        return decode(obj[1], 1)


@dataclass(frozen=True, slots=True)
class Located:
    """Source span [start,end) in ASCII characters. Operators include both operands."""

    expr: Expr
    start: int
    end: int
    children: tuple[Located, ...] = ()


def locate(source: str) -> Located:
    """Construct the tree with spans. Parsing Python syntax never evaluates the expression."""
    if type(source) is not str or not source.strip():
        raise Invalid("empty expression")
    if len(source) > 256 or not re.fullmatch("[a-z0-9 +*/()-]+", source):
        raise Unsupported("expected at most 256 ASCII polynomial characters")
    # Python accepts e.g. hexadecimal literals and complex numbers. Use decimal numerals only.
    if re.search(r"[0-9][a-z]", source):
        raise Unsupported("only decimal integers and explicit operators")
    offset = len(source) - len(source.lstrip())
    try:
        root = ast.parse(source.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Invalid("invalid expression syntax") from exc
    if sum(1 for _ in ast.walk(root)) > 192:
        raise Unsupported("syntax budget exceeded")

    def literal(node):
        sign = 1
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            node, sign = node.operand, -1
        if not isinstance(node, ast.Constant) or type(node.value) is not int:
            raise Unsupported("signed integer literal required")
        return sign * node.value

    def visit(node, depth):
        if depth > 14:
            raise Unsupported("expression depth exceeded")
        children = ()
        if isinstance(node, ast.Name):
            expr = Expr.variable(node.id)
        elif isinstance(node, (ast.Constant, ast.UnaryOp)):
            expr = Expr.number(literal(node))
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            expr = Expr.number(literal(node.left), literal(node.right))
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            children = tuple(visit(child, depth + 1) for child in (node.left, node.right))
            expr = Expr.combine(OPS[type(node.op)], *(c.expr for c in children))
        else:
            raise Unsupported("operation outside polynomial language")
        return Located(expr, node.col_offset + offset, node.end_col_offset + offset, children)

    return visit(root, 1)


def parse(source: str) -> Expr:
    return locate(source).expr
