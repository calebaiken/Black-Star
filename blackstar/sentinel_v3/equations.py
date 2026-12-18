"""Exact, bounded univariate solution sets and directional implications."""

from dataclasses import dataclass

import sympy as sp

from .grammar import combine, same_units
from .identities import allowed, numerator, polynomial_truth
from .types import Evidence, Refusal, Report, require
from .types import Outcome as O


@dataclass(frozen=True)
class Roots:
    points: frozenset
    complement: bool = False

    def minus(self, other):
        if self.complement and other.complement:
            return Roots(other.points - self.points)
        if self.complement:
            return Roots(self.points | other.points, True)
        if other.complement:
            return Roots(self.points & other.points)
        return Roots(self.points - other.points)

    def __bool__(self):
        return self.complement or bool(self.points)

    def describe(self):
        items = tuple(sorted(map(str, self.points)))
        if self.complement:
            return ("domain except {" + ", ".join(items) + "}",)
        return items


def equation(text, scope):
    require(
        isinstance(text, str) and len(text) <= 256 and text.count("=") == 1,
        "expected one equation with =",
    )
    left, right = (scope.parse(s) for s in text.split("="))
    same_units(left, right)
    return left, right


def polynomial_roots(expr, x):
    """All roots for degree ≤2, or fully split rational polynomials through degree 8."""
    require(
        expr.free_symbols <= {x} and expr.is_polynomial(x),
        "only univariate polynomial equations",
    )
    poly = sp.Poly(expr, x)
    if poly.is_zero:
        return Roots(frozenset(), True)
    require(
        poly.degree() <= 8 and all(c.is_Rational for c in poly.all_coeffs()),
        "bounded rational polynomial required",
    )
    if poly.degree() == 0:
        return Roots(frozenset())
    if poly.degree() == 1:
        return Roots(frozenset([-poly.nth(0) / poly.nth(1)]))
    if poly.degree() == 2:
        a, b, c = poly.all_coeffs()
        d = b * b - 4 * a * c
        require(abs(d.p) <= 10**15 and d.q <= 10**15, "radical factorization budget exceeded")
        return Roots(frozenset([(-b + sign * sp.sqrt(d)) / (2 * a) for sign in (-1, 1)]))
    require(
        all(abs(c.p) <= 10**8 and c.q <= 10**5 for c in poly.all_coeffs()),
        "factorization budget exceeded",
    )
    found = sp.polys.polytools.ground_roots(poly)
    require(
        sum(found.values()) == poly.degree(),
        "higher polynomial does not split over the rationals",
    )
    return Roots(frozenset(found))


def valid_at(guard, x, root):
    v = guard.value.subs(x, root)
    if guard.kind == "nonzero":
        require(v.is_zero is not None, "unresolved pole")
        return not v.is_zero
    ok = v.is_nonnegative if guard.kind == "nonnegative" else v.is_positive
    require(ok is not None, "undecidable branch condition")
    return ok


def solve(scope, sides, variable):
    x = scope.variable(variable).value
    left, right = sides
    require(
        (left.value.free_symbols | right.value.free_symbols) <= {x},
        "parameterized solution set",
    )
    special = False
    for a, b in (sides, sides[::-1]):
        # Canonicalization may pull out a scalar, e.g. sqrt(2*x) becomes
        # sqrt(2)*sqrt(x). Square the whole side to generate candidates only.
        if any(
            f.func == sp.Abs or (f.is_Pow and f.exp == sp.S.Half)
            for f in sp.Mul.make_args(a.value)
        ):
            require(scope.real, "complex root branches need a separate proof")
            poly = numerator(a.value**2 - b.value**2)
            special = True
            break
    else:
        poly = numerator(combine(left, right, "-").value)
    roots = polynomial_roots(poly, x)
    guards = scope.unresolved(left, right)
    if roots.complement:
        require(not special, "non-polynomial identity candidates require a branch proof")
        excluded = set()
        for g in guards:
            require(g.kind == "nonzero", "interval exclusion unsupported")
            zeros = polynomial_roots(numerator(g.value), x)
            if zeros.complement:
                raise Refusal("empty equation domain", O.DOMAIN_VIOLATION)
            excluded.update(v for v in zeros.points if allowed(scope, x, v))
        return Roots(frozenset(excluded), True)
    actual = set()
    for root in roots.points:
        if not allowed(scope, x, root) or not all(valid_at(g, x, root) for g in guards):
            continue
        # Substitution into the original relation rejects roots introduced by squaring.
        test = polynomial_truth(left.value.subs(x, root) - right.value.subs(x, root))
        require(test is not None, "could not verify a candidate root")
        if test:
            actual.add(root)
    return Roots(frozenset(actual))


def compare_sets(before, after, claim="equivalent", check="step"):
    require(claim in ("equivalent", "implies", "implied_by"), "unknown implication direction")
    missing = before.minus(after)
    extra = after.minus(before)
    evidence = (
        Evidence("before", str(before.describe())),
        Evidence("after", str(after.describe())),
    )
    detail = "solution sets coincide"
    status = O.VERIFIED
    relation = "complete_solution_set" if check == "solution_set" else "logical_equivalence"
    obligations = []
    if missing:
        obligations.append("restore the missing solutions")
    if extra:
        obligations.append("filter extraneous solutions against the original equation")
    if missing and extra:
        status, relation, detail = O.CONTRADICTED, "neither", "solutions both lost and gained"
    elif missing:
        status, relation, detail = (
            O.INCOMPLETE_SOLUTION,
            "sufficient",
            "new relation implies the original only",
        )
        if claim == "implied_by":
            status = O.VERIFIED
    elif extra:
        status, relation, detail = (
            O.EXTRANEOUS_SOLUTION,
            "necessary",
            "original implies the new relation only",
        )
        if claim == "implies":
            status = O.VERIFIED
    return Report(
        status,
        check,
        detail,
        relation,
        evidence,
        tuple(obligations),
        missing=missing.describe(),
        extraneous=extra.describe(),
    )


def solution_set(scope, reference, solutions, variable="x"):
    require(
        isinstance(solutions, (tuple, list)) and len(solutions) <= 16,
        "finite list of roots required",
    )
    var = scope.variable(variable)
    expected = solve(scope, equation(reference, scope), variable)
    values = set()
    for text in solutions:
        root = scope.parse(text)
        require(not root.value.free_symbols and not root.guards, "constant solutions required")
        same_units(var, root)
        # A root outside the domain is extra. Never infer mathematical inequality
        # merely because two representations have different expression trees.
        for other in sorted(expected.points, key=str):
            match = polynomial_truth(root.value - other)
            if match is True:
                values.add(other)
                break
            if match is None:
                raise Refusal("cannot distinguish submitted and expected roots", O.INCONCLUSIVE)
        else:
            values.add(root.value)
    if expected.complement:
        # A complement is relative to the declared domain. A submitted point
        # can be outside that domain even when there are no additional poles.
        outside = {v for v in values if not allowed(scope, var.value, v)}
        expected = Roots(expected.points | outside, True)
    return compare_sets(expected, Roots(frozenset(values)), check="solution_set")
