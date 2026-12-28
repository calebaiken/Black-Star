"""Restricted expression construction. Rejected AST nodes never reach a symbolic parser."""

import ast
import re
from dataclasses import dataclass

import sympy as sp

from ..sentinel import ONE, Dimension, DimensionError
from .types import Context, Outcome, Refusal, require
from .units import dimension

SIGN = ("positive", "negative", "nonnegative", "nonpositive")
LIMIT = 1024


@dataclass(frozen=True)
class Guard:
    value: sp.Expr
    kind: str = "nonzero"

    def __str__(self):
        return (
            f"{self.value}"
            + {"nonzero": " != 0", "nonnegative": " >= 0", "positive": " > 0"}[self.kind]
        )


@dataclass(frozen=True)
class Term:
    value: sp.Expr
    dimension: Dimension = ONE
    guards: tuple[Guard, ...] = ()
    terms: int = 1
    degree: int = 1
    nested: int = 0


def name_ok(name):
    return (
        isinstance(name, str)
        and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,23}", name)
        and name
        not in {"I", "pi", "True", "False", "None", "abs", "sqrt", "sin", "cos", "exp", "log"}
    )


def check_cost(terms, degree, nested):
    require(
        terms <= LIMIT and degree <= 48 and nested <= 4, "symbolic expansion budget exceeded"
    )


def guard(value, kind):
    g = Guard(value, kind)
    good = {
        "nonzero": value.is_zero is False,
        "nonnegative": value.is_nonnegative is True,
        "positive": value.is_positive is True,
    }
    bad = {
        "nonzero": value.is_zero is True,
        "nonnegative": value.is_negative is True,
        "positive": value.is_nonpositive is True,
    }
    if bad[kind]:
        raise Refusal(f"undefined expression, requires {g}", Outcome.DOMAIN_VIOLATION)
    return () if good[kind] else (g,)


def same_units(a, b):
    """Permit the untyped literal zero as additive identity."""
    if a.dimension == b.dimension or (b.value == 0 and b.dimension == ONE):
        return a.dimension
    if a.value == 0 and a.dimension == ONE:
        return b.dimension
    raise DimensionError("incompatible physical dimensions")


def combine(a, b, operator):
    guards = a.guards + b.guards
    nested = max(a.nested, b.nested)
    if operator in ("+", "-"):
        dim = same_units(a, b)
        degree = max(a.degree, b.degree)
        terms = a.terms + b.terms
        check_cost(terms, degree, nested)
        value = a.value + b.value if operator == "+" else a.value - b.value
    else:
        degree = a.degree + b.degree
        terms = a.terms * b.terms
        check_cost(terms, degree, nested)
        if operator == "*":
            dim = a.dimension * b.dimension
            value = a.value * b.value
        elif operator == "/":
            guards += guard(b.value, "nonzero")
            dim = a.dimension / b.dimension
            value = a.value / b.value
        else:
            raise Refusal("unsupported operator")
    return Term(value, dim, guards, terms, degree, nested)


def literal(node):
    """Parse bounded signed integers without evaluating Python."""
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        node = node.operand
        sign = -1
    else:
        sign = 1
    require(
        isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 10**9,
        "expected bounded integer literal",
    )
    return sign * node.value


def exponent(node):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        numerator, denominator = literal(node.left), literal(node.right)
        if not denominator:
            raise Refusal("exponent divides by zero", Outcome.DOMAIN_VIOLATION)
        require(1 <= denominator <= 12, "unsupported root index")
        power = sp.Rational(numerator, denominator)
    else:
        power = sp.Integer(literal(node))
    require(abs(power.p) <= 24, "power too large")
    return power


def raise_to(a, p, real=True):
    require(
        isinstance(p, sp.Rational) and abs(p.p) <= 24 and 1 <= p.q <= 12,
        "bounded rational power required",
    )
    n = max(1, abs(int(p.p)))
    degree = a.degree * n
    terms = a.terms**n
    nested = a.nested + int(p.q > 1)
    check_cost(terms, degree, nested)
    powers = tuple(e * int(p.p) for e in a.dimension.powers)
    if any(e % p.q for e in powers):
        raise DimensionError("nonintegral SI dimension after taking a root")
    dim = Dimension(tuple(e // int(p.q) for e in powers))
    guards = a.guards
    if real and p.q > 1:
        guards += guard(a.value, "positive" if p < 0 else "nonnegative")
    elif p <= 0:
        guards += guard(a.value, "nonzero")
    return Term(a.value**p, dim, guards, terms, degree, nested)


def tree(source):
    require(
        isinstance(source, str)
        and source.isascii()
        and 0 < len(source) <= 256
        and all(c not in source for c in ("#", "\\", "\n", "\r", "\x00")),
        "expected a short ASCII expression",
    )
    try:
        root = ast.parse(source.strip(), mode="eval")
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise Refusal("invalid syntax") from exc
    require(sum(1 for _ in ast.walk(root)) <= 96, "syntax tree too large")
    return root.body


class Scope:
    """Declared variables and proof obligations retained before cancellations."""

    def __init__(self, context):
        require(isinstance(context, Context), "expected a Context")
        require(
            context.domain in ("real", "complex", "integer") and context.branch == "principal",
            "unsupported domain or root convention",
        )
        self.context = context
        self.real = context.domain != "complex"
        self.symbols = {}
        self.excluded = []
        require(
            isinstance(context.symbols, dict) and len(context.symbols) <= 12,
            "expected at most twelve symbols",
        )
        for kind in (*SIGN, "integers", "nonzero"):
            group = getattr(context, kind)
            require(
                isinstance(group, (list, tuple))
                and len(group) <= 12
                and all(isinstance(x, str) for x in group),
                "invalid assumptions",
            )
            if kind != "nonzero":
                require(
                    set(group) <= context.symbols.keys(), "undeclared variable in assumptions"
                )
        for name, dim in context.symbols.items():
            require(name_ok(name), "invalid or reserved variable")
            props = {op: True for op in SIGN if name in getattr(context, op)}
            if context.domain == "integer" or name in context.integers:
                props["integer"] = True
            elif self.real:
                props["real"] = True
            if name in context.nonzero:
                props["zero"] = False
            if props.get("nonpositive") and props.get("nonnegative"):
                raise Refusal(
                    "singleton sign constraints require substitution", Outcome.INCONCLUSIVE
                )
            try:
                value = sp.Symbol(name, **props)
            except ValueError as exc:
                raise Refusal(
                    "inconsistent sign assumptions", Outcome.DOMAIN_VIOLATION
                ) from exc
            self.symbols[name] = Term(value, dimension(dim))
        deps = context.dependencies
        require(
            isinstance(deps, dict) and deps.keys() <= self.symbols.keys(),
            "unknown dependent variable",
        )
        for k, items in deps.items():
            require(
                isinstance(items, (tuple, list))
                and len(items) <= 12
                and set(items) <= self.symbols.keys()
                and k not in items,
                "invalid dependencies",
            )
        for source in context.nonzero:
            if source in self.symbols:
                continue
            term = self.parse(source)
            require(
                not term.guards and term.value.is_polynomial(*term.value.free_symbols),
                "nonzero assumptions require polynomials",
            )
            if term.value.is_zero is True or sp.expand(term.value) == 0:
                raise Refusal("impossible nonzero assumption", Outcome.DOMAIN_VIOLATION)
            self.excluded.append(term.value)

    def assumptions(self):
        c = self.context
        return tuple(
            [c.domain, c.branch + " branch"]
            + [f"{x} {op}" for op in (*SIGN, "integers", "nonzero") for x in getattr(c, op)]
            + [f"{k} depends on {','.join(v)}" for k, v in c.dependencies.items()]
        )

    def variable(self, name):
        require(name in self.symbols, "undeclared variable")
        return self.symbols[name]

    def independent(self, expression, variable):
        """Refuse partial calculus if a named dependent variable needs a chain rule."""
        deps = self.context.dependencies
        todo = [s.name for s in expression.free_symbols if s.name != variable]
        seen = set()
        while todo:
            var = todo.pop()
            if var in seen:
                continue
            seen.add(var)
            if variable in deps.get(var, ()):
                raise Refusal(
                    f"dependency on {variable} requires a supplied function",
                    Outcome.ASSUMPTION_DEPENDENT,
                    ("substitute the dependent function",),
                )
            todo.extend(deps.get(var, ()))

    def check_dependencies(self, term, variable):
        """Track implicit functions in retained guards as well as simplified values."""
        self.independent(term.value, variable)
        for g in term.guards:
            self.independent(g.value, variable)

    def unresolved(self, *terms):
        remaining = []
        for g in dict.fromkeys(g for t in terms for g in t.guards):
            if g.kind == "nonzero" and any(g.value in (v, -v) for v in self.excluded):
                continue
            remaining.append(g)
        return tuple(remaining)

    def parse(self, source, substitutions=None):
        return self._visit(tree(source), substitutions or {}, 0)

    def _visit(self, node, substitutions, depth):
        require(depth <= 14, "expression nesting too deep")

        def sub(child):
            return self._visit(child, substitutions, depth + 1)

        if isinstance(node, ast.Name):
            if node.id == "I" and not self.real:
                return Term(sp.I)
            if node.id == "pi":
                return Term(sp.pi)
            value = self.variable(node.id)
            return substitutions.get(node.id, value)
        if isinstance(node, ast.Constant):
            return Term(sp.Integer(literal(node)))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            a = sub(node.operand)
            return Term(
                -a.value if isinstance(node.op, ast.USub) else a.value,
                a.dimension,
                a.guards,
                a.terms,
                a.degree,
                a.nested,
            )
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                return raise_to(sub(node.left), exponent(node.right), self.real)
            op = {ast.Mult: "*", ast.Div: "/", ast.Add: "+", ast.Sub: "-"}.get(type(node.op))
            require(op, "operation outside the grammar")
            return combine(sub(node.left), sub(node.right), op)
        if isinstance(node, ast.Call):
            require(
                isinstance(node.func, ast.Name) and len(node.args) == 1 and not node.keywords,
                "only elementary unary functions",
            )
            name = node.func.id
            functions = {
                "abs": sp.Abs,
                "sin": sp.sin,
                "cos": sp.cos,
                "log": sp.log,
                "exp": sp.exp,
            }
            require(name in functions or name == "sqrt", "unsupported function")
            a = sub(node.args[0])
            if name == "sqrt":
                return raise_to(a, sp.Rational(1, 2), self.real)
            if name != "abs" and a.dimension != ONE:
                raise DimensionError("transcendental argument must be dimensionless")
            guards = a.guards
            if name == "log":
                guards += guard(a.value, "positive" if self.real else "nonzero")
            check_cost(a.terms, a.degree, a.nested + 1)
            # No evaluation of nested numerical exponentials or large trigonometric reductions.
            if name == "exp":
                require(
                    not a.value.has(sp.exp)
                    and (a.value.free_symbols or a.value.is_Integer and abs(a.value) <= 128),
                    "unsupported exponential",
                )
            value = functions[name](a.value)
            return Term(value, a.dimension, guards, a.terms, a.degree, a.nested + 1)
        if isinstance(node, ast.IfExp):
            require(
                depth == 0 and self.real, "piecewise allowed only at outer level over reals"
            )
            cond = node.test
            require(
                isinstance(cond, ast.Compare)
                and len(cond.ops) == 1
                and isinstance(cond.left, ast.Name),
                "expected variable compared with a constant",
            )
            var = sub(cond.left)
            right = sub(cond.comparators[0])
            require(
                var.value.is_Symbol and right.value.is_Rational and not right.guards,
                "rational threshold required",
            )
            same_units(var, right)
            op = {ast.Lt: sp.Lt, ast.Gt: sp.Gt, ast.LtE: sp.Le, ast.GtE: sp.Ge}.get(
                type(cond.ops[0])
            )
            require(op, "invalid branch predicate")
            a, b = sub(node.body), sub(node.orelse)
            require(
                not (a.guards or b.guards),
                "conditional singularities require separate branch proofs",
            )
            value = sp.Piecewise((a.value, op(var.value, right.value)), (b.value, True))
            return Term(
                value, same_units(a, b), (), a.terms + b.terms, max(a.degree, b.degree), 1
            )
        raise Refusal("unsupported expression syntax")
