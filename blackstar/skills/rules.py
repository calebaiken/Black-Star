"""Deterministic supplied skills over MIR expressions.

Every executor is a total function from a MIR expression to either ``None`` (not
applicable) or an :class:`Action`.  Rules are deliberately *supplied
primitives*: deterministic mathematical procedures implemented by hand.  The
learned components in this investigation only select among them and consolidate
sequences of them; they never execute model-emitted text.

Rules are global, deterministic transducers.  A rule walks the expression in
canonical preorder and acts at the first applicable site (or across the whole
expression where the operation is naturally global, such as arithmetic
folding).  Making the mathematical execution deterministic keeps the search
problem focused on *which* skill to apply next, which is the quantity the
learned selector can actually influence.
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import gcd, isqrt

from ..mir import Store
from ..mir.nodes import MIRError

# ``arith`` would otherwise have been called PRIMITIVE; keep these aliases for
# callers that prefer the more descriptive spelling.
PRIMITIVES = "primitives"

RULE_ORDER: tuple[str, ...] = (
    "arith",
    "collect_terms",
    "expand",
    "factor_common",
    "diff_squares",
    "add_fractions",
    "cancel_common",
    "cancel_product",
    "differentiate",
    "substitute",
)

PURE_RULES: frozenset[str] = frozenset(
    {
        "arith",
        "collect_terms",
        "expand",
        "factor_common",
        "diff_squares",
        "add_fractions",
        "cancel_common",
        "cancel_product",
    }
)

DERIVATE_RULES: frozenset[str] = frozenset({"differentiate", "substitute"})


@dataclass(frozen=True)
class Action:
    """A verified-candidate transition proposed by a skill."""

    rule: str
    result: int
    guards: tuple[tuple[str, int], ...] = ()
    address: tuple[int, ...] = ()
    var: str | None = None
    target: str | None = None
    replacement: str | None = None
    macro: str | None = None
    steps: tuple[Action, ...] = ()

    @property
    def primitive_steps(self) -> int:
        return len(self.steps) if self.steps else 1


# ---------------------------------------------------------------------------
# small algebra helpers


def _split_coeff(store: Store, nid: int) -> tuple[int, list[int], Fraction]:
    """Split a term into sign (+/-1), symbolic factors and positive coefficient."""
    node = store.get(nid)
    if node.op == "num":
        value = Fraction(node.value)
        return (1 if value >= 0 else -1), [], abs(value)
    if node.op == "neg":
        sign, factors, coeff = _split_coeff(store, node.args[0])
        return -sign, factors, coeff
    if node.op == "mul":
        sign = 1
        factors: list[int] = []
        coeff = Fraction(1)
        for arg in node.args:
            s2, f2, c2 = _split_coeff(store, arg)
            sign *= s2
            factors.extend(f2)
            coeff *= c2
        return sign, factors, coeff
    return 1, [nid], Fraction(1)


def _build_term(store: Store, sign: int, factors: list[int], coeff: Fraction) -> int:
    """Build a canonical product from sign, symbolic factors and coefficient."""
    if coeff == 0:
        return store.num(0)
    if coeff < 0:
        sign = -sign
        coeff = -coeff
    parts: list[int] = []
    if coeff != 1:
        parts.append(store.num(coeff))
    parts.extend(factors)
    if not parts:
        body = store.num(1)
    elif len(parts) == 1:
        body = parts[0]
    else:
        body = store.mul(*parts)
    return store.neg(body) if sign < 0 else body


def _smart_mul(store: Store, *factors: int) -> int:
    """Multiply while skipping numeric ones and folding numeric constants."""
    if not factors:
        return store.num(1)
    coeff = Fraction(1)
    rest: list[int] = []
    for factor in factors:
        node = store.get(factor)
        if node.op == "num":
            coeff *= Fraction(node.value)
        else:
            rest.append(factor)
    if coeff == 0:
        return store.num(0)
    if coeff != 1 or not rest:
        rest.append(store.num(coeff))
    if len(rest) == 1:
        return rest[0]
    return store.mul(*rest)


def _rational_gcd(values: list[Fraction]) -> Fraction:
    """Largest positive rational dividing all values (values are >= 0)."""
    if not values:
        return Fraction(1)
    num = 0
    den = 1
    for value in values:
        num = gcd(num, abs(value.numerator))
        den = den * value.denominator // gcd(den, value.denominator)
    if num == 0:
        return Fraction(1)
    return Fraction(num, den)


def _global_rewrite(store: Store, nid: int, rewrite):
    """Apply a local rewriter at the first matching preorder site and rebuild."""
    for address, current in store.walk(nid):
        replacement = rewrite(store, current)
        if replacement is not None and replacement != current:
            return store.replace_at(nid, address, replacement), address
    return None, ()


# ---------------------------------------------------------------------------
# arith


def arith_subtree(store: Store, nid: int) -> int:
    """Fold arithmetic constants throughout the subtree (no like-term merge)."""
    node = store.get(nid)
    op = node.op
    if op in ("num", "var"):
        return nid
    if op == "neg":
        child = arith_subtree(store, node.args[0])
        cnode = store.get(child)
        if cnode.op == "num":
            return store.num(-Fraction(cnode.value))
        if cnode.op == "neg":
            return cnode.args[0]
        return store.neg(child)
    if op == "add":
        flat: list[int] = []
        const = Fraction(0)
        for arg in node.args:
            simplified = arith_subtree(store, arg)
            snode = store.get(simplified)
            if snode.op == "num":
                const += Fraction(snode.value)
            elif snode.op == "add":
                for inner in snode.args:
                    innode = store.get(inner)
                    if innode.op == "num":
                        const += Fraction(innode.value)
                    else:
                        flat.append(inner)
            else:
                flat.append(simplified)
        if const != 0 or not flat:
            flat.append(store.num(const))
        if len(flat) == 1:
            return flat[0]
        return store.add(*flat)
    if op == "mul":
        flat = []
        coeff = Fraction(1)
        for arg in node.args:
            simplified = arith_subtree(store, arg)
            snode = store.get(simplified)
            if snode.op == "num":
                coeff *= Fraction(snode.value)
                if coeff == 0:
                    return store.num(0)
            elif snode.op == "mul":
                for inner in snode.args:
                    innode = store.get(inner)
                    if innode.op == "num":
                        coeff *= Fraction(innode.value)
                        if coeff == 0:
                            return store.num(0)
                    else:
                        flat.append(inner)
            else:
                flat.append(simplified)
        if coeff != 1 or not flat:
            flat.append(store.num(coeff))
        if len(flat) == 1:
            return flat[0]
        return store.mul(*flat)
    if op == "div":
        num = arith_subtree(store, node.args[0])
        den = arith_subtree(store, node.args[1])
        nnum, nden = store.get(num), store.get(den)
        if nden.op == "num" and Fraction(nden.value) == 0:
            return store.div(num, den)
        if nnum.op == "num" and Fraction(nnum.value) == 0:
            return store.num(0)
        if nden.op == "num":
            dv = Fraction(nden.value)
            if dv == 1:
                return num
            if dv == -1:
                return store.neg(num)
            if nnum.op == "num" and dv != 0:
                return store.num(Fraction(nnum.value) / dv)
        return store.div(num, den)
    if op == "pow":
        base = arith_subtree(store, node.args[0])
        exp = int(node.value)
        nbase = store.get(base)
        if exp == 1:
            return base
        if nbase.op == "num":
            bv = Fraction(nbase.value)
            if bv == 0 and exp <= 0:
                return store.pow(base, exp)
            return store.num(bv**exp)
        return store.pow(base, exp)
    if op in ("sqrt", "log", "exp", "sin", "cos"):
        child = arith_subtree(store, node.args[0])
        if child == node.args[0]:
            return nid
        return {
            "sqrt": store.sqrt,
            "log": store.log,
            "exp": store.exp,
            "sin": store.sin,
            "cos": store.cos,
        }[op](child)
    return nid


def _arith_rule(store: Store, nid: int) -> int | None:
    out = arith_subtree(store, nid)
    return out if out != nid else None


# ---------------------------------------------------------------------------
# collect_terms


def _collect_add(store: Store, args: list[int]) -> int:
    terms: list[int] = []
    for arg in args:
        node = store.get(arg)
        if node.op == "add":
            terms.extend(node.args)
        else:
            terms.append(arg)
    groups: dict[tuple[int, ...], Fraction] = {}
    order: list[tuple[int, ...]] = []
    for term in terms:
        sign, factors, coeff = _split_coeff(store, term)
        key = tuple(sorted(factors, key=lambda x: store.get(x).sexp))
        if key not in groups:
            groups[key] = Fraction(0)
            order.append(key)
        groups[key] += sign * coeff
    out: list[int] = []
    for key in order:
        coeff = groups[key]
        if coeff == 0:
            continue
        out.append(_build_term(store, 1, list(key), coeff))
    if not out:
        return store.num(0)
    if len(out) == 1:
        return out[0]
    return store.add(*out)


def collect_subtree(store: Store, nid: int) -> int:
    node = store.get(nid)
    op = node.op
    if op in ("num", "var"):
        return nid
    if op == "add":
        args = []
        for arg in node.args:
            simplified = collect_subtree(store, arg)
            snode = store.get(simplified)
            if snode.op == "add":
                args.extend(snode.args)
            else:
                args.append(simplified)
        return _collect_add(store, args)
    if op == "neg":
        child = collect_subtree(store, node.args[0])
        return store.neg(child)
    if op == "mul":
        return store.mul(*(collect_subtree(store, arg) for arg in node.args))
    if op == "div":
        return store.div(
            collect_subtree(store, node.args[0]), collect_subtree(store, node.args[1])
        )
    if op == "pow":
        return store.pow(collect_subtree(store, node.args[0]), int(node.value))
    if op in ("sqrt", "log", "exp", "sin", "cos"):
        child = collect_subtree(store, node.args[0])
        if child == node.args[0]:
            return nid
        return {
            "sqrt": store.sqrt,
            "log": store.log,
            "exp": store.exp,
            "sin": store.sin,
            "cos": store.cos,
        }[op](child)
    return nid


def _collect_rule(store: Store, nid: int) -> int | None:
    out = collect_subtree(store, nid)
    return out if out != nid else None


# ---------------------------------------------------------------------------
# expand


def _expand(store: Store, nid: int, cap: int = 64) -> int | None:
    node = store.get(nid)
    op = node.op
    if op in ("num", "var"):
        return nid
    if op == "neg":
        child = _expand(store, node.args[0], cap)
        if child is None:
            return None
        cnode = store.get(child)
        if cnode.op == "add":
            return store.add(*(store.neg(arg) for arg in cnode.args))
        return store.neg(child)
    if op == "add":
        args = []
        for arg in node.args:
            child = _expand(store, arg, cap)
            if child is None:
                return None
            snode = store.get(child)
            if snode.op == "add":
                args.extend(snode.args)
            else:
                args.append(child)
        if len(args) > cap:
            return None
        return store.add(*args)
    if op == "mul":
        factors = []
        for arg in node.args:
            child = _expand(store, arg, cap)
            if child is None:
                return None
            snode = store.get(child)
            if snode.op == "mul":
                factors.extend(snode.args)
            else:
                factors.append(child)
        # distribute factors over additive factors
        terms: list[int] = [store.num(1)]
        for factor in factors:
            fnode = store.get(factor)
            options = list(fnode.args) if fnode.op == "add" else [factor]
            new_terms: list[int] = []
            for term in terms:
                for option in options:
                    new_terms.append(_smart_mul(store, term, option))
                    if len(new_terms) > cap:
                        return None
            terms = new_terms
        if len(terms) == 1:
            return terms[0]
        return store.add(*terms)
    if op == "div":
        num = _expand(store, node.args[0], cap)
        den = _expand(store, node.args[1], cap)
        if num is None or den is None:
            return None
        return store.div(num, den)
    if op == "pow":
        base = _expand(store, node.args[0], cap)
        exponent = int(node.value)
        if base is None:
            return None
        bnode = store.get(base)
        if exponent > 0 and bnode.op == "mul":
            pieces = []
            for factor in bnode.args:
                powered = _expand(store, store.pow(factor, exponent), cap)
                if powered is None:
                    return None
                pieces.append(powered)
            product = store.mul(*pieces) if len(pieces) > 1 else pieces[0]
            return _expand(store, product, cap)
        if exponent >= 2 and bnode.op == "add":
            result = store.num(1)
            for _ in range(exponent):
                result = _smart_mul(store, result, base)
                expanded = _expand(store, result, cap)
                if expanded is None:
                    return None
                result = expanded
            return result
        return store.pow(base, exponent)
    if op in ("sqrt", "log", "exp", "sin", "cos"):
        child = _expand(store, node.args[0], cap)
        if child is None:
            return None
        return {
            "sqrt": store.sqrt,
            "log": store.log,
            "exp": store.exp,
            "sin": store.sin,
            "cos": store.cos,
        }[op](child)
    return nid


def _expand_rule(store: Store, nid: int) -> int | None:
    out = _expand(store, nid)
    return out if out is not None and out != nid else None


# ---------------------------------------------------------------------------
# factor_common


def _factor_at(store: Store, nid: int) -> int | None:
    node = store.get(nid)
    if node.op != "add" or len(node.args) < 2:
        return None
    decomposed = [_split_coeff(store, term) for term in node.args]
    if any(not factors for _, factors, _ in decomposed):
        # still allow numeric factoring when some terms are constants
        pass
    counters: list[dict[int, int]] = []
    for _, factors, _ in decomposed:
        counter: dict[int, int] = {}
        for factor in factors:
            counter[factor] = counter.get(factor, 0) + 1
        counters.append(counter)
    common: dict[int, int] = {}
    if all(counters):
        for factor, count in counters[0].items():
            common[factor] = min(count, *(c.get(factor, 0) for c in counters[1:]))
        common = {k: v for k, v in common.items() if v > 0}
    numeric_common = _rational_gcd([coeff for _, _, coeff in decomposed])
    if not common and numeric_common == 1:
        return None
    common_factors: list[int] = []
    for factor, count in common.items():
        common_factors.extend([factor] * count)
    # sort common factors in canonical order for reproducible construction
    common_factors.sort(key=lambda x: store.get(x).sexp)
    residual_terms: list[int] = []
    for sign, factors, coeff in decomposed:
        remaining = list(factors)
        for factor, count in common.items():
            for _ in range(count):
                remaining.remove(factor)
        new_coeff = coeff / numeric_common
        residual_terms.append(_build_term(store, sign, remaining, new_coeff))
    if not common_factors and numeric_common == 1:
        return None
    residual = residual_terms[0] if len(residual_terms) == 1 else store.add(*residual_terms)
    parts: list[int] = []
    if numeric_common != 1:
        parts.append(store.num(numeric_common))
    parts.extend(common_factors)
    parts.append(residual)
    result = store.mul(*parts) if len(parts) > 1 else parts[0]
    return result if result != nid else None


def _factor_rule(store: Store, nid: int) -> tuple[int, tuple[int, ...]] | None:
    out, address = _global_rewrite(store, nid, _factor_at)
    return (out, address) if out is not None else None


# ---------------------------------------------------------------------------
# diff_squares


def _as_square(store: Store, nid: int) -> int | None:
    node = store.get(nid)
    if node.op == "num":
        value = Fraction(node.value)
        if value < 0:
            return None
        num, den = value.numerator, value.denominator
        rn, rd = isqrt(num), isqrt(den)
        if rn * rn == num and rd * rd == den:
            return store.num(Fraction(rn, rd))
        return None
    if node.op == "pow" and int(node.value) == 2:
        return node.args[0]
    if node.op == "mul":
        bases: list[int] = []
        for arg in node.args:
            base = _as_square(store, arg)
            if base is None:
                return None
            bnode = store.get(base)
            if bnode.op == "num" and Fraction(bnode.value) == 1:
                continue
            bases.append(base)
        if not bases:
            return store.num(1)
        if len(bases) == 1:
            return bases[0]
        return store.mul(*bases)
    return None


def _diff_squares_at(store: Store, nid: int) -> int | None:
    node = store.get(nid)
    if node.op != "add" or len(node.args) != 2:
        return None
    positive: list[int] = []
    negative: list[int] = []
    for term in node.args:
        tnode = store.get(term)
        if tnode.op == "neg":
            base = _as_square(store, tnode.args[0])
            if base is not None:
                negative.append(base)
        else:
            base = _as_square(store, term)
            if base is not None:
                positive.append(base)
    if len(positive) != 1 or len(negative) != 1:
        return None
    a, b = positive[0], negative[0]
    result = store.mul(store.add(a, store.neg(b)), store.add(a, b))
    return result if result != nid else None


def _diff_squares_rule(store: Store, nid: int) -> tuple[int, tuple[int, ...]] | None:
    out, address = _global_rewrite(store, nid, _diff_squares_at)
    return (out, address) if out is not None else None


# ---------------------------------------------------------------------------
# fractions and cancellation


def _fraction_terms(store: Store, nid: int) -> tuple[int, int] | None:
    node = store.get(nid)
    if node.op == "div":
        return node.args[0], node.args[1]
    if node.op == "neg":
        inner = store.get(node.args[0])
        if inner.op == "div":
            return store.neg(inner.args[0]), inner.args[1]
    return None


def _add_fractions_at(store: Store, nid: int) -> int | None:
    node = store.get(nid)
    if node.op != "add":
        return None
    positions: list[int] = []
    for index, arg in enumerate(node.args):
        if _fraction_terms(store, arg) is not None:
            positions.append(index)
    if len(positions) < 2:
        return None
    i, j = positions[0], positions[1]
    n1, d1 = _fraction_terms(store, node.args[i])  # type: ignore[misc]
    n2, d2 = _fraction_terms(store, node.args[j])  # type: ignore[misc]
    numerator = store.add(_smart_mul(store, n1, d2), _smart_mul(store, n2, d1))
    denominator = _smart_mul(store, d1, d2)
    combined = store.div(numerator, denominator)
    args = [arg for k, arg in enumerate(node.args) if k not in (i, j)]
    args.append(combined)
    result = store.add(*args) if len(args) > 1 else args[0]
    return result if result != nid else None


def _add_fractions_rule(store: Store, nid: int) -> tuple[int, tuple[int, ...]] | None:
    out, address = _global_rewrite(store, nid, _add_fractions_at)
    return (out, address) if out is not None else None


def _cancel_factors(
    store: Store, num_factors: list[int], den_factors: list[int], ratio: Fraction
) -> tuple[list[int], list[int], list[tuple[str, int]]]:
    """Cancel common symbolic factors and return (num, den, guards)."""
    guards: list[tuple[str, int]] = []
    remaining_num = list(num_factors)
    remaining_den: list[int] = []
    used: set[int] = set()
    for factor in den_factors:
        if factor in remaining_num and factor not in used:
            remaining_num.remove(factor)
            used.add(factor)
            guards.append(("!=0", factor))
        else:
            remaining_den.append(factor)
    return remaining_num, remaining_den, guards


def _assemble_ratio(
    store: Store, ratio: Fraction, num_factors: list[int], den_factors: list[int]
) -> int:
    negative = ratio < 0
    ratio = abs(ratio)
    p, q = ratio.numerator, ratio.denominator
    num_parts: list[int] = []
    if p != 1 or not num_factors:
        num_parts.append(store.num(p))
    num_parts.extend(num_factors)
    if len(num_parts) == 1:
        numerator = num_parts[0]
    else:
        numerator = store.mul(*num_parts)
    if negative:
        numerator = store.neg(numerator)
    den_parts: list[int] = []
    if q != 1 or not den_factors:
        den_parts.append(store.num(q))
    den_parts.extend(den_factors)
    if len(den_parts) == 1:
        denominator = den_parts[0]
    else:
        denominator = store.mul(*den_parts)
    dnode = store.get(denominator)
    if dnode.op == "num" and Fraction(dnode.value) == 1:
        return numerator
    return store.div(numerator, denominator)


def _cancel_div_at(store: Store, nid: int) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    node = store.get(nid)
    if node.op != "div":
        return None
    nN, nD = node.args
    sN, fN, cN = _split_coeff(store, nN)
    sD, fD, cD = _split_coeff(store, nD)
    if sD < 0 or cD == 0:
        return None
    ratio = Fraction(sN * cN, sD * cD)
    num_rem, den_rem, guards = _cancel_factors(store, fN, fD, ratio)
    result = _assemble_ratio(store, ratio, num_rem, den_rem)
    if result == nid:
        return None
    return result, tuple(guards)


def _cancel_common_rule(
    store: Store, nid: int
) -> tuple[int, tuple[int, ...], tuple[tuple[str, int], ...]] | None:
    for address, current in store.walk(nid):
        found = _cancel_div_at(store, current)
        if found is not None:
            replacement, guards = found
            return store.replace_at(nid, address, replacement), address, guards
    return None


def _cancel_mul_at(store: Store, nid: int) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    node = store.get(nid)
    if node.op != "mul":
        return None
    has_div = any(store.get(arg).op == "div" for arg in node.args)
    if not has_div:
        return None
    num_factors: list[int] = []
    den_factors: list[int] = []
    ratio = Fraction(1)
    for arg in node.args:
        anode = store.get(arg)
        if anode.op == "div":
            sN, fN, cN = _split_coeff(store, anode.args[0])
            sD, fD, cD = _split_coeff(store, anode.args[1])
            if sD < 0 or cD == 0:
                return None
            ratio *= Fraction(sN * cN, sD * cD)
            num_factors.extend(fN)
            den_factors.extend(fD)
        else:
            sign, factors, coeff = _split_coeff(store, arg)
            ratio *= sign * coeff
            num_factors.extend(factors)
    num_rem, den_rem, guards = _cancel_factors(store, num_factors, den_factors, ratio)
    result = _assemble_ratio(store, ratio, num_rem, den_rem)
    if result == nid:
        return None
    return result, tuple(guards)


def _cancel_product_rule(
    store: Store, nid: int
) -> tuple[int, tuple[int, ...], tuple[tuple[str, int], ...]] | None:
    for address, current in store.walk(nid):
        found = _cancel_mul_at(store, current)
        if found is not None:
            replacement, guards = found
            return store.replace_at(nid, address, replacement), address, guards
    return None


# ---------------------------------------------------------------------------
# differentiation


def derivative(store: Store, nid: int, variable: str) -> int:
    """Raw symbolic derivative with respect to ``variable`` (no simplification)."""
    node = store.get(nid)
    op = node.op
    if op == "num":
        return store.num(0)
    if op == "var":
        return store.num(1) if node.value == variable else store.num(0)
    if op == "add":
        return store.add(*(derivative(store, arg, variable) for arg in node.args))
    if op == "neg":
        return store.neg(derivative(store, node.args[0], variable))
    if op == "mul":
        args = list(node.args)
        terms: list[int] = []
        for index, arg in enumerate(args):
            if store.get(arg).op == "num" and Fraction(store.get(arg).value) == 0:
                continue
            others = [other for j, other in enumerate(args) if j != index]
            factors = [derivative(store, arg, variable), *others]
            terms.append(store.mul(*factors) if len(factors) > 1 else factors[0])
        if not terms:
            return store.num(0)
        return store.add(*terms) if len(terms) > 1 else terms[0]
    if op == "div":
        nN, nD = node.args
        num = store.add(
            _smart_mul(store, derivative(store, nN, variable), nD),
            store.neg(_smart_mul(store, nN, derivative(store, nD, variable))),
        )
        den = store.pow(nD, 2)
        return store.div(num, den)
    if op == "pow":
        base = node.args[0]
        exponent = int(node.value)
        if exponent == 0:
            return store.num(0)
        bderiv = derivative(store, base, variable)
        factors = [store.num(exponent)]
        if exponent - 1 != 0:
            factors.append(store.pow(base, exponent - 1))
        factors.append(bderiv)
        return store.mul(*factors)
    if op == "sin":
        return store.mul(store.cos(node.args[0]), derivative(store, node.args[0], variable))
    if op == "cos":
        return store.mul(
            store.neg(store.sin(node.args[0])), derivative(store, node.args[0], variable)
        )
    if op == "exp":
        return store.mul(store.exp(node.args[0]), derivative(store, node.args[0], variable))
    if op == "log":
        return store.div(derivative(store, node.args[0], variable), node.args[0])
    if op == "sqrt":
        return store.div(
            derivative(store, node.args[0], variable),
            _smart_mul(store, store.num(2), store.sqrt(node.args[0])),
        )
    raise MIRError(f"unsupported derivative node {op}")


def substitute_variable(store: Store, nid: int, name: str, replacement: int) -> int:
    """Replace every occurrence of symbol ``name`` by a canonical expression."""
    node = store.get(nid)
    if node.op == "var":
        return replacement if node.value == name else nid
    if node.op in ("num",):
        return nid
    args = [substitute_variable(store, arg, name, replacement) for arg in node.args]
    if args == list(node.args):
        return nid
    if node.op == "add":
        return store.add(*args)
    if node.op == "mul":
        return store.mul(*args)
    if node.op == "neg":
        return store.neg(args[0])
    if node.op == "div":
        return store.div(args[0], args[1])
    if node.op == "pow":
        return store.pow(args[0], int(node.value))
    if node.op in ("sqrt", "log", "exp", "sin", "cos"):
        return {
            "sqrt": store.sqrt,
            "log": store.log,
            "exp": store.exp,
            "sin": store.sin,
            "cos": store.cos,
        }[node.op](args[0])
    return nid


# ---------------------------------------------------------------------------
# public engine API


def raw_actions(
    store: Store,
    state: int,
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
) -> list[Action]:
    """Generate every applicable supplied primitive action for ``state``.

    Oversized intermediate expressions are rejected by the MIR size cap and
    treated as non-applicable rather than aborting the search.
    """
    try:
        return _raw_actions(store, state, var=var, substitutions=substitutions)
    except MIRError:
        return []


def _raw_actions(
    store: Store,
    state: int,
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
) -> list[Action]:
    actions: list[Action] = []
    out = _arith_rule(store, state)
    if out is not None:
        actions.append(Action("arith", out))
    out = _collect_rule(store, state)
    if out is not None:
        actions.append(Action("collect_terms", out))
    out = _expand_rule(store, state)
    if out is not None:
        actions.append(Action("expand", out))
    found = _factor_rule(store, state)
    if found is not None:
        out, address = found
        actions.append(Action("factor_common", out, address=address))
    found = _diff_squares_rule(store, state)
    if found is not None:
        out, address = found
        actions.append(Action("diff_squares", out, address=address))
    found = _add_fractions_rule(store, state)
    if found is not None:
        out, address = found
        actions.append(Action("add_fractions", out, address=address))
    found = _cancel_common_rule(store, state)
    if found is not None:
        out, address, guards = found
        actions.append(Action("cancel_common", out, guards=guards, address=address))
    found = _cancel_product_rule(store, state)
    if found is not None:
        out, address, guards = found
        actions.append(Action("cancel_product", out, guards=guards, address=address))
    if var is not None:
        try:
            out = derivative(store, state, var)
        except MIRError:
            out = None
        if out is not None and out != state:
            actions.append(Action("differentiate", out, var=var))
    for target, replacement in substitutions:
        out = substitute_variable(store, state, target, replacement)
        if out != state:
            actions.append(
                Action(
                    "substitute",
                    out,
                    target=target,
                    replacement=store.render(replacement),
                )
            )
    return actions


def apply_rule(
    store: Store,
    state: int,
    rule: str,
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
) -> Action | None:
    """Return the single deterministic action for ``rule`` at ``state``."""
    for action in raw_actions(store, state, var=var, substitutions=substitutions):
        if action.rule == rule:
            return action
    return None


def apply_macro(
    store: Store,
    state: int,
    steps: tuple[str, ...],
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
    name: str | None = None,
) -> Action | None:
    """Execute a macro's rule-name sequence deterministically from ``state``."""
    current = state
    done: list[Action] = []
    guards: list[tuple[str, int]] = []
    try:
        for rule in steps:
            action = apply_rule(store, current, rule, var=var, substitutions=substitutions)
            if action is None:
                return None
            done.append(action)
            guards.extend(action.guards)
            current = action.result
    except MIRError:
        return None
    if not done or current == state:
        return None
    label = name or ("m_" + "_".join(steps))
    return Action(
        rule=label,
        result=current,
        guards=tuple(_dedupe_guards(guards)),
        address=done[0].address,
        macro=label,
        steps=tuple(done),
    )


def _dedupe_guards(guards: list[tuple[str, int]]) -> list[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    out: list[tuple[str, int]] = []
    for guard in guards:
        if guard not in seen:
            seen.add(guard)
            out.append(guard)
    return out


# Compatibility aliases some scripts may import.
raws = raw_actions


def action_guards_labels(store: Store, action: Action) -> tuple[str, ...]:
    return tuple(store.render(nid) for kind, nid in action.guards if kind == "!=0")


__all__ = [
    "PURE_RULES",
    "RULE_ORDER",
    "Action",
    "apply_macro",
    "apply_rule",
    "arith_subtree",
    "collect_subtree",
    "derivative",
    "raw_actions",
    "raws",
    "substitute_variable",
]
