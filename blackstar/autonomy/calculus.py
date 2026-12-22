"""Typed differentiation plans on AXIOM trees. Selection, binding and execution are distinct.

A plan is one [expand, rule, left, right] record per binary occurrence in
preorder. Edges point to child derivatives. No expression emitted by a model
is executed. The optional quotient wrapper always retains the original hole.
"""

import ast
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

from ..composition.expressions import Expr, Invalid, Op, Unsupported, parse

STOP, PLUS, MINUS, TIMES, POWER = range(5)
RULES = {Op.ADD: PLUS, Op.SUB: MINUS, Op.MUL: TIMES, Op.POWER: POWER}


@dataclass(frozen=True)
class Request:
    expression: Expr
    variable: str
    divide: bool


class Undefined(ValueError):
    """A literal zero divisor makes the input undefined everywhere."""


class Obligation(ValueError):
    """The caller must restrict the original domain before any cancellation."""


@lru_cache(maxsize=4096)
def request(text, domain="real"):
    if domain not in ("real", "nonzero"):
        raise Unsupported("real or nonzero real domain required")
    if not isinstance(text, str) or not text.strip():
        raise Invalid("missing expression")
    if len(text) > 256 or not text.isascii() or any(c in text for c in "#\n\r\\\x00"):
        raise Unsupported("outside the source budget")
    text = text.strip()
    try:
        root = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise Invalid("invalid syntax") from exc
    if any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, ast.Div)
        and isinstance(n.right, ast.Constant)
        and type(n.right.value) is int
        and n.right.value == 0
        for n in ast.walk(root)
    ):
        raise Undefined("zero divisor")
    divide = (
        isinstance(root, ast.BinOp)
        and isinstance(root.op, ast.Div)
        and isinstance(root.right, ast.Name)
    )
    poly = parse(ast.get_source_segment(text, root.left) if divide else text)
    if len(poly.variables) != 1:
        raise Unsupported("single independent variable required")
    (variable,) = poly.variables
    if divide and root.right.id != variable:
        raise Unsupported("only division by the independent variable")
    if divide and domain != "nonzero":
        raise Obligation(f"require {variable} != 0")
    return Request(poly, variable, divide)


def operators(expr, start=1):
    """Indices in the PR #6 tree encoding. Index zero is padding."""
    if expr.children:
        a, b = expr.children
        yield start, start + 1, start + 1 + a.size, expr
        yield from operators(a, start + 1)
        yield from operators(b, start + 1 + a.size)


def structural(expr):
    """Deterministic control and development annotations. Structural dependency is syntactic."""
    steps = []
    for _, _, _, node in operators(expr):
        a, b = node.children
        left, right = bool(a.variables), bool(b.variables)
        expand = (left and right) or (node.op is Op.POWER and left and bool(a.children))
        rule = RULES[node.op] if left or right else STOP
        steps.append([int(expand), rule, int(left), int(right)])
    return steps


def has_motif(expr):
    return any(
        node.op is Op.MUL
        and all(c.variables for c in node.children)
        and any(c.op is Op.POWER and c.children[0].children for c in node.children)
        for _, _, _, node in operators(expr)
    )


def _sum(a, b, factor=1):
    c = a.copy()
    for i, value in b.items():
        c[i] = c.get(i, 0) + factor * value
    return {i: v for i, v in c.items() if v}


def _mul(a, b):
    c = {}
    for i, x in a.items():
        for j, y in b.items():
            c[i + j] = c.get(i + j, 0) + x * y
    return {i: v for i, v in c.items() if v}


ONE = {0: Fraction(1)}
VARIABLE = {1: Fraction(1)}


def _power(a, n):
    result = ONE
    for _ in range(n):
        result = _mul(result, a)
    return result


def _apply(node, step, a, b, da, db):
    """Use supplied local derivative formulas only where the proposed program requests them."""
    selected, rule, left, right = step
    if rule == STOP:
        if selected or left or right:
            raise Invalid("stop with active derivative edges")
        return {}
    if rule != RULES[node.op]:
        raise Invalid("ill-typed rule")
    if rule == POWER:
        if right or (selected and not left):
            raise Invalid("invalid power binding")
        if not left:
            return {}
        n = int(node.children[1].value)
        outer = _mul({0: Fraction(n)}, _power(a, n - 1))
        return _mul(outer, da) if selected else outer
    if selected != int(left and right):
        raise Invalid("address and operand count disagree")
    u = da if left else {}
    v = db if right else {}
    if rule == TIMES:
        return _sum(_mul(u, b), _mul(a, v))
    return _sum(u, v, -1 if rule == MINUS else 1)


def execute(query, program):
    """Exact sparse Laurent result. Return no substitute for an invalid program."""
    count = (query.expression.size - 1) // 2
    if (
        type(program) is not list
        or len(program) != count
        or any(
            type(step) is not list
            or len(step) != 4
            or any(
                type(v) is not int or not 0 <= v <= (4 if i == 1 else 1)
                for i, v in enumerate(step)
            )
            for step in program
        )
    ):
        raise Invalid("incomplete or malformed plan")
    instructions = iter(program)

    def pair(node):
        if node.op is Op.NUMBER:
            return {0: node.value}, {}
        if node.op is Op.VARIABLE:
            return VARIABLE, ONE
        step = next(instructions)
        (a, da), (b, db) = map(pair, node.children)
        if node.op is Op.POWER:
            value = _power(a, int(node.children[1].value))
        elif node.op is Op.MUL:
            value = _mul(a, b)
        else:
            value = _sum(a, b, -1 if node.op is Op.SUB else 1)
        return value, _apply(node, step, a, b, da, db)

    value, derivative = pair(query.expression)
    if query.divide:
        numerator = _sum(_mul(VARIABLE, derivative), value, -1)
        return {k - 2: c for k, c in numerator.items()}
    return derivative


def render(coefficients, variable):
    parts = []
    for n, c in sorted(coefficients.items(), reverse=True):
        if not c:
            continue
        if abs(n) > 24 or abs(c.numerator) > 10**9 or c.denominator > 10**6:
            raise Unsupported("answer literal limit")
        sign = "-" if c < 0 else "+" if parts else ""
        factor = "" if n and abs(c) == 1 else str(abs(c))
        symbol = "" if not n else variable if n == 1 else f"{variable}**{n}"
        parts.append(sign + factor + ("*" if factor and symbol else "") + symbol)
    answer = "".join(parts) or "0"
    if len(answer) > 256:
        raise Unsupported("answer character limit")
    return answer


def propose(text, domain, program):
    """Never infer the missing part of a neural prediction from the exact control."""
    result = {"program": program, "answer": None, "status": "malformed"}
    try:
        query = request(text, domain)
    except Undefined:
        return {**result, "status": "domain_violation"}
    except Obligation as exc:
        return {**result, "status": "obligation", "requires": str(exc)}
    except Unsupported:
        return {**result, "status": "unsupported"}
    except Invalid:
        return result
    try:
        answer = render(execute(query, program), query.variable)
    except Invalid:
        return {**result, "status": "abstain"}
    except Unsupported:
        return {**result, "status": "decode_limit"}
    return {**result, "status": "decoded", "answer": answer}
