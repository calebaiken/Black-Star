"""Bounded independent Laurent-series grading of answers using rational arithmetic.

Only the answer grammar is recognized. There is no differentiation, solver, eval,
floating-point sampling or dependence on the training generator's polynomial code.
"""

import ast
from fractions import Fraction as Q
from functools import lru_cache


class Ungradable(ValueError):
    pass


def guard(condition):
    if not condition:
        raise Ungradable("outside the finite rational power grammar")


@lru_cache(maxsize=32768)
def coefficients(text, variable, domain):
    """Return immutable pairs of (exponent, coefficient) or None. Preserve poles."""
    if (
        not isinstance(text, str)
        or not 0 < len(text) <= 256
        or not text.isascii()
        or any(c in text for c in "#\\\r\n")
    ):
        return None
    budget = 4096

    def clean(items):
        nonlocal budget
        result = {}
        for n, c in items:
            budget -= 1
            guard(
                budget >= 0
                and abs(n) <= 64
                and n.denominator <= 12
                and c.numerator.bit_length() <= 1024
                and c.denominator.bit_length() <= 1024
            )
            result[n] = result.get(n, Q(0)) + c
        guard(len(result) <= 64)
        return {n: c for n, c in result.items() if c}

    def times(a, b):
        return clean((n + m, c * d) for n, c in a.items() for m, d in b.items())

    def inverse(a):
        guard(len(a) == 1)
        n, c = next(iter(a.items()))
        guard(n == 0 or domain in ("nonzero", "positive"))
        return {-n: 1 / c}

    def visit(node, depth):
        guard(depth <= 14)

        def sub(x):
            return visit(x, depth + 1)

        if isinstance(node, ast.Constant):
            guard(type(node.value) is int and abs(node.value) <= 10**9)
            return {Q(0): Q(node.value)} if node.value else {}
        if isinstance(node, ast.Name):
            guard(node.id == variable)
            return {Q(1): Q(1)}
        if isinstance(node, ast.UnaryOp):
            guard(isinstance(node.op, (ast.UAdd, ast.USub)))
            sign = -1 if isinstance(node.op, ast.USub) else 1
            return clean((n, c * sign) for n, c in sub(node.operand).items())
        guard(isinstance(node, ast.BinOp))
        a, b = sub(node.left), sub(node.right)
        if isinstance(node.op, (ast.Add, ast.Sub)):
            sign = -1 if isinstance(node.op, ast.Sub) else 1
            return clean([*a.items(), *((n, c * sign) for n, c in b.items())])
        if isinstance(node.op, ast.Mult):
            return times(a, b)
        if isinstance(node.op, ast.Div):
            return times(a, inverse(b))
        guard(isinstance(node.op, ast.Pow) and set(b) <= {Q(0)})
        power = b.get(Q(0), Q(0))
        guard(abs(power.numerator) <= 24 and power.denominator <= 12)
        if power.denominator != 1:
            guard(domain == "positive" and a == {Q(1): Q(1)})
            return {power: Q(1)}
        if power <= 0:
            a = inverse(a)
        result = {Q(0): Q(1)}
        for _ in range(abs(int(power))):
            result = times(a, result)
        return result

    try:
        root = ast.parse(text.strip(), mode="eval")
        guard(sum(1 for _ in ast.walk(root)) <= 96)
        return tuple(sorted(visit(root.body, 0).items(), reverse=True))
    except (ValueError, TypeError, SyntaxError, RecursionError, ArithmeticError):
        return None
