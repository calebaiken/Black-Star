"""Exact algebra and branch checks. Sampling can disprove, never certify an identity."""

import itertools
from dataclasses import replace
from math import prod

import sympy as sp

from .grammar import Term, same_units
from .types import Evidence, Refusal, Report, require
from .types import Outcome as O


def expansion_cost(expr):
    if expr.is_Add:
        count = sum(expansion_cost(a) for a in expr.args)
    elif expr.is_Mul:
        count = prod(expansion_cost(a) for a in expr.args)
    elif expr.is_Pow and expr.exp.is_Integer:
        require(abs(expr.exp) <= 64, "power outside proof budget")
        count = expansion_cost(expr.base) ** abs(int(expr.exp))
    else:
        count = 1
    require(count <= 4096, "identity expansion budget exceeded")
    return count


def numerator(value):
    require(sp.count_ops(value) <= 256, "expression too large for comparison")
    n, d = value.as_numer_denom()
    expansion_cost(n)
    expansion_cost(d)
    return sp.expand(n, log=False, power_base=False, power_exp=False)


def polynomial_truth(value):
    """Prove via an exact numerator, or refute via nonzero polynomial coefficients."""
    if value == 0:
        return True
    if value.has(sp.sin):
        # A single orientation of the Pythagorean identity avoids rewrite loops.
        value = value.replace(
            lambda t: t.is_Pow and t.exp == 2 and t.base.func == sp.sin,
            lambda t: 1 - sp.cos(t.base.args[0]) ** 2,
        )
    diff = numerator(value)
    if diff == 0:
        return True
    if diff.is_zero is False:
        return False
    variables = sorted(diff.free_symbols, key=str)
    if variables and diff.is_polynomial(*variables):
        coefficients = sp.Poly(diff, *variables).coeffs()
        if any(c.is_zero is False for c in coefficients):
            return False
    return None


def allowed(scope, var, point, replacements=None):
    props = ("integer", "real", "positive", "negative", "nonnegative", "nonpositive")
    for p in props:
        if getattr(var, "is_" + p) is True:
            status = getattr(point, "is_" + p)
            require(status is not None, "cannot classify root in domain")
            if not status:
                return False
    if var.is_zero is False:
        if point.is_zero is None:
            raise Refusal(
                "nonzero restriction unproved", O.ASSUMPTION_DEPENDENT, (f"{point} != 0",)
            )
        if point.is_zero:
            return False
    for expr in scope.excluded:
        if expr.has(var):
            test = expr.xreplace(replacements or {var: point})
            if any(test in (other, -other) for other in scope.excluded):
                continue
            if test.is_zero is None:
                raise Refusal(
                    "parameter-dependent exclusion", O.ASSUMPTION_DEPENDENT, (f"{test} != 0",)
                )
            if test.is_zero:
                return False
    return True


def branch_truth(diff, scope):
    """Prove each open region and test the exact boundary values separately."""
    require(len(diff.free_symbols) == 1 and scope.real, "one real piecewise variable required")
    x = next(iter(diff.free_symbols))
    require(not x.is_integer, "integer piecewise claims need a discrete domain proof")
    cuts = {sp.Integer(0)}
    for pw in diff.atoms(sp.Piecewise):
        for _, cond in pw.args[:-1]:
            require(cond.lhs == x and cond.rhs.is_Rational, "nonlinear branch")
            cuts.add(cond.rhs)
    for ab in diff.atoms(sp.Abs):
        arg = ab.args[0]
        require(arg.is_polynomial(x), "unsupported absolute value")
        p = sp.Poly(arg, x)
        require(p.degree() == 1 and p.domain.is_Exact, "affine absolute value required")
        cuts.add(-p.nth(0) / p.nth(1))
    require(
        len(cuts) <= 10 and all(t.is_Rational for t in cuts),
        "too many or nonrational boundaries",
    )
    cuts = sorted(cuts)
    tests = []
    for t in cuts:
        if allowed(scope, x, t):
            tests.append(polynomial_truth(diff.subs(x, t)))
    probes = [cuts[0] - 1, *[(a + b) / 2 for a, b in itertools.pairwise(cuts)], cuts[-1] + 1]
    for t in probes:
        # Finitely many excluded points do not remove an open interval.
        if t < 0 and x.is_nonnegative or t > 0 and x.is_nonpositive:
            continue
        subs = {}
        for pw in diff.atoms(sp.Piecewise):
            for val, cond in pw.args:
                if cond.subs(x, t) == sp.true:
                    subs[pw] = val
                    break
        region = diff.xreplace(subs)
        for ab in region.atoms(sp.Abs):
            arg = ab.args[0]
            region = region.xreplace({ab: arg if arg.subs(x, t) > 0 else -arg})
        tests.append(polynomial_truth(region))
    return False if False in tests else True if tests and all(tests) else None


def counterexample(diff, scope, guards):
    """Substitution is used only to refute, with exact small integer/algebraic witnesses."""
    symbols = sorted(
        diff.free_symbols | {s for g in guards for s in g.value.free_symbols}, key=str
    )
    if not 1 <= len(symbols) <= 4 or scope.context.dependencies:
        return None
    # Probe coordinate axes, then a few joint points. Trig tests use exact special angles.
    points = [(sp.Integer(n),) * len(symbols) for n in (0, 1, -1, 2, -2)]
    for i in range(len(symbols)):
        for v in (sp.Integer(1), sp.Integer(-1), sp.pi / 2):
            points.append(tuple(v if j == i else sp.Integer(0) for j in range(len(symbols))))
    for point in points:
        values = dict(zip(symbols, point))
        if not all(allowed(scope, x, v) for x, v in values.items()):
            continue
        if any(
            g.value.xreplace(values).is_zero is not False
            if g.kind == "nonzero"
            else getattr(g.value.xreplace(values), "is_" + g.kind) is not True
            for g in guards
        ):
            continue
        if any(e.xreplace(values).is_zero is not False for e in scope.excluded):
            continue
        witness = diff.xreplace(values)
        if witness.is_algebraic and witness.is_zero is False and witness.is_finite:
            return Evidence("exact counterexample", f"at {values}, difference = {witness}")
    return None


def compare(scope, left, right, check="identity", relation="equality"):
    same_units(left, right)
    guards = scope.unresolved(left, right)
    diff = left.value - right.value
    if diff == 0:
        status = True
        proof = "exact cancellation"
    elif diff.has(sp.Piecewise, sp.Abs):
        if guards:
            raise Refusal("branch-dependent singularities need separate proofs")
        status = branch_truth(diff, scope)
        proof = "exact interval and endpoint comparison"
    else:
        status = polynomial_truth(diff)
        proof = "exact numerator comparison"
    obligations = tuple(map(str, guards))
    if status is True and guards:
        return Report(
            O.ASSUMPTION_DEPENDENT,
            check,
            "identity only on the common domain",
            "conditional_equivalence",
            (Evidence(proof, "difference vanishes after retaining guards"),),
            obligations,
        )
    if status is True:
        return Report(
            O.VERIFIED,
            check,
            "exact on the declared domain",
            relation,
            (Evidence(proof, "zero difference"),),
        )
    if status is None or guards:
        witness = counterexample(diff, scope, guards)
        if witness is not None:
            return Report(
                O.CONTRADICTED,
                check,
                "counterexample in declared domain",
                "unequal",
                (witness,),
            )
    if status is False and not scope.context.dependencies and not guards:
        return Report(
            O.CONTRADICTED,
            check,
            "expressions differ on the declared domain",
            "unequal",
            (Evidence(proof, "nonzero difference"),),
        )
    return Report(
        O.INCONCLUSIVE,
        check,
        "no decision within the bounded proof rules",
        obligations=obligations or ("prove or disprove the remaining identity",),
    )


def smooth_region(scope, term):
    radicals = [v for v in term.value.atoms(sp.Pow) if not v.exp.is_Integer]
    if not scope.real and (radicals or term.value.has(sp.log)):
        raise Refusal(
            "complex branches require an explicit analytic region",
            O.ASSUMPTION_DEPENDENT,
            ("specify a region avoiding the cut",),
        )
    for item in radicals:
        if item.base.is_positive is not True:
            raise Refusal(
                "root differentiability at the boundary is unproved",
                O.ASSUMPTION_DEPENDENT,
                (f"{item.base} > 0",),
            )


def calculus(
    scope, check, candidate, reference, variable="x", constant="C", bounds=None, at=None
):
    a = scope.parse(candidate)
    b = scope.parse(reference)
    var = scope.variable(variable)
    x = var.value
    require(not x.is_integer, "continuous calculus requires a continuous variable")
    for item in (a, b):
        scope.check_dependencies(item, variable)
        require(
            not item.value.has(sp.Piecewise, sp.Abs),
            "nonsmooth calculus requires a separate boundary check",
        )
    if check == "derivative":
        smooth_region(scope, b)
        b = replace(b, value=sp.diff(b.value, x), dimension=b.dimension / var.dimension)
    elif check in ("primitive", "general_integral"):
        if check == "general_integral":
            c = scope.variable(constant)
            require(
                c.value != x and c.value not in b.value.free_symbols,
                "invalid integration constant",
            )
            # Varying C must keep the integrand and all other terms fixed.
            # A declaration such as y(C) permits y = -C, cancelling an offset.
            if scope.context.dependencies.get(constant):
                raise Refusal(
                    "the integration constant has a declared dependency",
                    O.ASSUMPTION_DEPENDENT,
                    (f"establish that {constant} can vary freely",),
                )
            for item in (a, b):
                scope.check_dependencies(item, constant)
            require(
                not scope.unresolved(a, b)
                and not scope.excluded
                and (not x.is_nonzero or x.is_positive or x.is_negative),
                "general integrals require a connected interval",
            )
            require(
                c.value.is_zero is not False
                and not c.value.is_integer
                and c.value.is_nonnegative is not True
                and c.value.is_nonpositive is not True,
                "integration constant must be unrestricted",
            )
            if not a.value.has(c.value):
                partial = calculus(scope, "primitive", candidate, reference, variable)
                if partial.outcome == O.VERIFIED:
                    return Report(
                        O.INCOMPLETE_SOLUTION,
                        check,
                        "one primitive only",
                        "sufficient",
                        partial.evidence,
                        (f"supply an arbitrary {constant}",),
                    )
                return replace(partial, check=check)
            coefficient = sp.diff(a.value, c.value)
            require(
                coefficient.is_Rational and coefficient != 0,
                "constant must span all additive offsets",
            )
        smooth_region(scope, a)
        a = replace(a, value=sp.diff(a.value, x), dimension=a.dimension / var.dimension)
    elif check == "definite_integral":
        require(isinstance(bounds, (list, tuple)) and len(bounds) == 2, "two bounds required")
        require(
            x not in a.value.free_symbols
            and not x.is_nonzero
            and not b.guards
            and not scope.excluded
            and b.value.is_polynomial(x),
            "definite integral requires a polynomial on the interval",
        )
        low, high = (scope.parse(v) for v in bounds)
        require(
            all(
                t.value.is_Rational and not t.guards and allowed(scope, x, t.value)
                for t in (low, high)
            ),
            "bounds outside domain",
        )
        same_units(var, low)
        same_units(var, high)
        poly = sp.Poly(b.value, x)
        value = sum(
            c * (high.value ** (n + 1) - low.value ** (n + 1)) / (n + 1)
            for (n,), c in poly.terms()
        )
        b = Term(value, b.dimension * var.dimension)
    elif check == "limit":
        point = scope.parse(at)
        same_units(point, var)
        require(
            x not in a.value.free_symbols
            and point.value.is_Rational
            and not point.guards
            and not (x.is_nonnegative or x.is_nonpositive),
            "need an interior rational point",
        )
        num, den = b.value.as_numer_denom()
        require(
            num.is_polynomial(x) and den.is_polynomial(x),
            "finite rational function limit required",
        )
        # A canceled factor may remove the point but not a punctured neighbourhood.
        require(
            all(
                g.kind == "nonzero"
                and g.value.free_symbols == {x}
                and g.value.is_polynomial(x)
                and numerator(g.value) != 0
                for g in b.guards
            ),
            "cannot prove punctured domain",
        )
        for _ in range(49):
            top, bottom = num.subs(x, point.value), den.subs(x, point.value)
            if bottom.is_zero is False:
                b = Term(top / bottom, b.dimension)
                break
            require(top == bottom == 0, "divergent or one-sided limit")
            num, den = sp.diff(num, x), sp.diff(den, x)
        else:
            raise Refusal("limit exceeds degree budget")
    else:
        raise Refusal("unknown calculus operation")
    return compare(scope, a, b, check)
