"""Grading only. No encoder, confidence, family label or planted answer enters here."""

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
from time import perf_counter

import sympy as sp

from ..composition.expressions import Op, Unsupported
from .domains import Field, coefficients
from .ir import Candidate, Equality, Parts


class Status(str, Enum):
    proposed = "proposed"
    numerically_screened = "numerically_screened"
    independently_stress_tested = "independently_stress_tested"
    refuted = "refuted"
    symbolically_verified = "symbolically_verified"
    formally_proved = "formally_proved"
    unresolved = "unresolved"
    timeout = "timeout"
    invalid_expression = "invalid_expression"
    domain_error = "domain_error"
    resource_limit = "resource_limit"


@dataclass(frozen=True)
class Verdict:
    status: Status
    evidence: str
    history: tuple[Status, ...] = (Status.proposed,)
    novelty_review: str = "unreviewed"


def symbolic(expr):
    if expr.op is Op.NUMBER:
        return sp.Rational(expr.value.numerator, expr.value.denominator)
    if expr.op is Op.VARIABLE:
        return sp.Symbol(expr.value, real=True)
    a, b = map(symbolic, expr.children)
    return {
        Op.ADD: lambda: a + b,
        Op.SUB: lambda: a - b,
        Op.MUL: lambda: a * b,
        Op.POWER: lambda: a**b,
    }[expr.op]()


def scalar_equality(claim: Equality):
    # Bound the dense polynomial coefficient count before any symbolic expansion.
    # AXIOM cost bounds total degree even for nested powers.
    from math import comb

    sides = (claim.left, claim.right)
    variables = set().union(
        *(p.variables for s in sides for p in (s.numerator, s.denominator, *s.nonzero))
    )
    degree = max(
        claim.left.numerator.cost + claim.right.denominator.cost,
        claim.right.numerator.cost + claim.left.denominator.cost,
        *(g.cost for s in sides for g in s.nonzero),
    )
    if comb(degree + len(variables), len(variables)) > 100_000:
        return Verdict(Status.resource_limit, "dense polynomial coefficient budget")
    guards = [symbolic(g) for side in (claim.left, claim.right) for g in side.nonzero]
    if any(sp.expand(g) == 0 for g in guards):
        return Verdict(Status.domain_error, "identically zero denominator guard")
    a, b = claim.left, claim.right
    diff = sp.expand(
        symbolic(a.numerator) * symbolic(b.denominator)
        - symbolic(b.numerator) * symbolic(a.denominator)
    )
    return Verdict(
        Status.symbolically_verified if diff == 0 else Status.refuted,
        "exact cross product on intersection of declared nonzero domains",
    )


def series(c, order):
    if c.domain != "A" or not 0 <= order <= 128:
        raise ValueError("invalid series")
    v = [1] + [0] * order
    for t in c.terms:
        if t > 0:
            for n in range(t, order + 1):
                v[n] += v[n - t]
        else:
            for n in range(order, -t - 1, -1):
                v[n] -= v[n + t]
    return tuple(v)


def _multiply(a, b):
    p = [0] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            p[i + j] += u * v
    return p


def partition_check(parts, c, deadline):
    history = [Status.proposed]
    for n, status in (
        (12, Status.numerically_screened),
        (36, Status.independently_stress_tested),
    ):
        if perf_counter() >= deadline:
            return Verdict(Status.timeout, "deadline", tuple(history))
        predicted = series(c, n)
        observed = coefficients(parts, n).values
        if predicted != observed:
            at = next(i for i, (u, v) in enumerate(zip(predicted, observed)) if u != v)
            return Verdict(
                Status.refuted,
                f"coefficient q^{at}: {predicted[at]} versus {observed[at]}",
                tuple(history),
            )
        history.append(status)
    # Cross multiply by all unit denominators. Capped parts use their literal finite sum.
    left = right = [1]
    degree = 0

    def binomial(s):
        return [1] + [0] * (s - 1) + [-1]

    for restriction in parts:
        for s in restriction.sizes():
            degree += s * (restriction.cap or 1)
            if degree > 1024:
                return Verdict(
                    Status.resource_limit, "cross-product degree budget", tuple(history)
                )
            if restriction.cap is None:
                right = _multiply(right, binomial(s))
            else:
                p = [int(i % s == 0) for i in range(s * restriction.cap + 1)]
                left = _multiply(left, p)
    for t in c.terms:
        if t > 0:
            left = _multiply(left, binomial(t))
        else:
            right = _multiply(right, binomial(-t))
    return Verdict(
        Status.symbolically_verified if left == right else Status.refuted,
        "integer-polynomial cross multiplication in Z[[q]]",
        tuple(history),
    )


def invariant_check(field, c, deadline):
    x, y = sp.symbols("x y", real=True)
    h = sp.Poly(symbolic(c.polynomial()), x, y, domain=sp.QQ)
    if h.total_degree() < 1:
        return Verdict(Status.unresolved, "constant invariant excluded")
    hx, hy = h.diff(x), h.diff(y)
    history = [Status.proposed]
    for points, status in (
        (((1, 1), (-1, 2)), Status.numerically_screened),
        (
            ((3, 2), (0, -3), (Fraction(1, 2), Fraction(-2, 3))),
            Status.independently_stress_tested,
        ),
    ):
        for a, b in points:
            if perf_counter() >= deadline:
                return Verdict(Status.timeout, "deadline", tuple(history))
            u, v = field.at(a, b)
            residual = hx.eval({x: a, y: b}) * u + hy.eval({x: a, y: b}) * v
            if residual:
                return Verdict(
                    Status.refuted, f"Lie derivative {residual} at ({a},{b})", tuple(history)
                )
        history.append(status)

    def poly(p):
        return sp.Poly.from_dict({(i, j): a for i, j, a in p}, (x, y), domain=sp.QQ)

    residual = hx * poly(field.dx) + hy * poly(field.dy)
    return Verdict(
        Status.symbolically_verified if residual.is_zero else Status.refuted,
        "exact polynomial Lie derivative: " + str(residual.as_expr()),
        tuple(history),
    )


def verify(system, c, deadline=float("inf")):
    try:
        if perf_counter() >= deadline:
            return Verdict(Status.timeout, "deadline")
        if not isinstance(c, Candidate):
            return Verdict(Status.invalid_expression, "typed candidate required")
        if isinstance(system, Field) and c.domain == "B":
            result = invariant_check(system, c, deadline)
        elif (
            isinstance(system, tuple)
            and 1 <= len(system) <= 4
            and all(isinstance(p, Parts) for p in system)
            and c.domain == "A"
        ):
            result = partition_check(system, c, deadline)
        else:
            return Verdict(Status.domain_error, "candidate and system domains disagree")
        if perf_counter() >= deadline:
            return Verdict(
                Status.timeout, "verification completed after deadline", result.history
            )
        return result
    except Unsupported as exc:
        return Verdict(Status.resource_limit, str(exc))
    except ZeroDivisionError as exc:
        return Verdict(Status.domain_error, str(exc))
    except (TypeError, ValueError) as exc:
        return Verdict(Status.invalid_expression, str(exc))
