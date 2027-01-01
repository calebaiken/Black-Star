"""Domain-aware exact equivalence for MIR expressions.

Verdicts use total-on-domain semantics: ``valid`` means both sides are defined
at every point satisfying the assumptions and are equal there.  ``conditional``
means the sides agree wherever both are defined, but at least one side is
undefined somewhere on the assumed domain.  ``refuted`` means both sides are
defined at a witnessed point and have different values.  ``unknown`` is
returned when neither an exact identity nor a witness is found.

Exact rational identities and counterexamples are exact.  Transcendental
counterexamples use 40-digit evaluation and are labelled as such.
"""
# ruff: noqa: BLE001, S110, S112

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable
from dataclasses import dataclass, field
from fractions import Fraction

import sympy as sp

from .guards import (
    Assumptions,
    Guard,
    guard_implied,
    guard_label,
    guard_status_at,
    real_number,
    required_guards,
    to_sympy,
)
from .nodes import MIRError, Store


@dataclass(frozen=True)
class EquivalenceReport:
    status: str  # valid | conditional | refuted | unknown
    obligations: tuple[str, ...] = ()
    extra_guards: tuple[str, ...] = ()
    counterexample: dict[str, str] = field(default_factory=dict)
    difference: str = ""
    method: str = ""
    defined_at_witness: bool = True

    @property
    def is_total(self) -> bool:
        return self.status == "valid"

    @property
    def equal_where_defined(self) -> bool | None:
        if self.status in {"valid", "conditional"}:
            return True
        if self.status == "refuted":
            return False
        return None

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "obligations": list(self.obligations),
            "extra_guards": list(self.extra_guards),
            "counterexample": dict(self.counterexample),
            "difference": self.difference,
            "method": self.method,
            "defined_at_witness": self.defined_at_witness,
        }


def _rebuild(store: Store, nid: int, args: list[int]) -> int:
    node = store.get(nid)
    op = node.op
    if op == "add":
        return store.add(*args)
    if op == "mul":
        return store.mul(*args)
    if op == "neg":
        return store.neg(args[0])
    if op == "div":
        return store.div(args[0], args[1])
    if op == "pow":
        return store.pow(args[0], int(node.value))
    if op in {"sqrt", "log", "exp", "sin", "cos"}:
        return getattr(store, op)(args[0])
    return nid


def _guarded_extension(store: Store, nid: int, guards: set[Guard]) -> int:
    """Apply sound conditional rewrites that need explicit side conditions.

    The rewrites are deliberately one-directional (log of product/power/quotient,
    sqrt of product/quotient).  Conditions under which the rewrite is valid are
    added to ``guards`` so no assumption is silently dropped.
    """
    node = store.get(nid)
    if not node.args:
        return nid
    args = [_guarded_extension(store, a, guards) for a in node.args]
    cur = _rebuild(store, nid, args)
    cnode = store.get(cur)
    op = cnode.op
    if op == "mul":
        exps = [a for a in cnode.args if store.get(a).op == "exp"]
        if len(exps) >= 2:
            rest = [a for a in cnode.args if store.get(a).op != "exp"]
            combined = store.exp(store.add(*(store.get(e).args[0] for e in exps)))
            return store.mul(*rest, combined)
    if op == "log" and len(cnode.args) == 1:
        arg = store.get(cnode.args[0])
        if arg.op == "mul" and len(arg.args) >= 2:
            for f in arg.args:
                guards.add(Guard(">0", f))
            return store.add(*(store.log(f) for f in arg.args))
        if arg.op == "div":
            a, b = arg.args
            guards.add(Guard(">0", a))
            guards.add(Guard(">0", b))
            return store.sub(store.log(a), store.log(b))
        if arg.op == "pow":
            base = arg.args[0]
            k = int(arg.value)  # type: ignore[arg-type]
            guards.add(Guard(">0", base))
            return store.mul(store.num(k), store.log(base))
    if op == "sqrt" and len(cnode.args) == 1:
        arg = store.get(cnode.args[0])
        if arg.op == "mul" and len(arg.args) >= 2:
            for f in arg.args:
                guards.add(Guard(">=0", f))
            return store.mul(*(store.sqrt(f) for f in arg.args))
        if arg.op == "div":
            a, b = arg.args
            guards.add(Guard(">=0", a))
            guards.add(Guard(">0", b))
            return store.div(store.sqrt(a), store.sqrt(b))
        if arg.op == "pow" and int(arg.value) == 2:  # type: ignore[arg-type]
            base = arg.args[0]
            guards.add(Guard(">=0", base))
            return base
    return cur


def _difference_zero(lhs: sp.Expr, rhs: sp.Expr) -> tuple[bool, str, sp.Expr]:
    diff = lhs - rhs
    try:
        if diff == 0:
            return True, "exact_zero", diff
    except Exception:  # pragma: no cover - defensive against SymPy errors
        pass
    try:
        if sp.cancel(diff) == 0:
            return True, "exact_rational_cancel", sp.Integer(0)
    except Exception:
        pass
    try:
        if sp.expand(diff) == 0:
            return True, "exact_expand", sp.Integer(0)
    except Exception:
        pass
    # General simplification can be super-linear on larger expressions.  Only
    # attempt it on small residuals; the exact fast paths above already decide
    # polynomial and rational-function identities.
    try:
        if sp.count_ops(diff) > 70:
            return False, "not_zero_fast_paths", diff
        simp = sp.simplify(diff)
        if simp == 0:
            return True, "sympy_exact_simplify", sp.Integer(0)
        if sp.simplify(sp.trigsimp(diff)) == 0:
            return True, "sympy_trigsimp", sp.Integer(0)
        return False, "not_zero_after_symbolic_check", simp
    except Exception:
        return False, "symbolic_check_error", diff


def _candidate_points(
    store: Store, symbols: tuple[str, ...], assumptions: Assumptions, limit: int = 600
) -> Iterable[dict[str, Fraction]]:
    base = [
        Fraction(-3),
        Fraction(-2),
        Fraction(-1),
        Fraction(-1, 2),
        Fraction(0),
        Fraction(1, 2),
        Fraction(1),
        Fraction(2),
        Fraction(3),
    ]
    excluded_ids: list[int] = []
    from .nodes import parse as _parse

    for text in sorted(assumptions.excluded):
        try:
            excluded_ids.append(_parse(store, text))
        except MIRError:
            raise MIRError(f"invalid excluded expression: {text!r}")
    # Cancellation can remove every occurrence of a restricted symbol.
    # The witness still has to satisfy the original exclusions, including poles.
    obligations = {Guard("!=0", e) for e in excluded_ids}
    for nid in excluded_ids:
        obligations.update(required_guards(store, nid))
    symbols = tuple(sorted(set(symbols).union(*(store.variables(e) for e in excluded_ids))))
    if not symbols:
        if all(guard_status_at(store, g, {}, {}) for g in obligations):
            return [{}]
        return []
    if len(symbols) <= 2:
        pts = (
            dict(zip(symbols, vals)) for vals in itertools.product(base, repeat=len(symbols))
        )
    else:
        rng = random.Random(0)
        vals_all: list[dict[str, Fraction]] = []
        simple = [Fraction(-3), Fraction(-1), Fraction(0), Fraction(1), Fraction(2)]
        for combo in itertools.product(simple, repeat=len(symbols)):
            vals_all.append(dict(zip(symbols, combo)))
            # Reserve half the budget for variation in the leading coordinates.
            if len(vals_all) >= max(1, limit // 2):
                break
        for _ in range(max(0, limit - len(vals_all))):
            vals_all.append({s: rng.choice(base) for s in symbols})
        pts = iter(vals_all)
    out = []
    for p in pts:
        if not assumptions.point_ok(p):
            continue
        cache: dict[int, sp.Expr] = {}
        if any(guard_status_at(store, g, p, cache) is not True for g in obligations):
            continue
        out.append(p)
        if len(out) >= limit:
            break
    return out


def _common_domain_at(
    store: Store, required: frozenset[Guard], point: dict[str, Fraction]
) -> tuple[bool, dict[int, sp.Expr]]:
    cache: dict[int, sp.Expr] = {}
    for g in required:
        ok = guard_status_at(store, g, point, cache)
        if not ok:
            return False, cache
    return True, cache


def _values_at(
    store: Store,
    lhs_id: int,
    rhs_id: int,
    point: dict[str, Fraction],
    cache: dict[int, sp.Expr],
) -> tuple[sp.Expr | None, sp.Expr | None]:
    lval = real_number(to_sympy(store, lhs_id, cache), point)
    rval = real_number(to_sympy(store, rhs_id, cache), point) if lval is not None else None
    return lval, rval


def _find_counterexample(
    store: Store,
    lhs_id: int,
    rhs_id: int,
    names: tuple[str, ...],
    assumptions: Assumptions,
    defined_required: frozenset[Guard],
    max_points: int = 600,
):
    for p in _candidate_points(store, names, assumptions, max_points):
        ok, cache = _common_domain_at(store, defined_required, p)
        if not ok:
            continue
        lval, rval = _values_at(store, lhs_id, rhs_id, p, cache)
        if lval is None or rval is None:
            continue
        exact = bool(
            getattr(lval, "is_Rational", False) and getattr(rval, "is_Rational", False)
        )
        try:
            if exact:
                unequal = lval != rval
                dstr = str(lval - rval)
            else:
                delta = sp.N(lval - rval, 40)
                unequal = abs(delta) > sp.Float("1e-25")
                dstr = str(sp.N(delta, 12))
        except Exception:
            continue
        if unequal:
            point = {k: str(v) for k, v in p.items()}
            method = "exact_witness" if exact else "high_precision_witness_40_digits"
            return point, dstr, method
    return None


def equivalence(
    store: Store,
    lhs: int,
    rhs: int,
    assumptions: Assumptions | None = None,
    *,
    max_points: int = 600,
) -> EquivalenceReport:
    """Classify ``lhs = rhs`` under ``assumptions`` with explicit side conditions."""
    A = assumptions or Assumptions()
    lhs0, rhs0 = lhs, rhs
    names = tuple(sorted(store.variables(lhs0) | store.variables(rhs0)))
    orig_required = frozenset(required_guards(store, lhs0)) | frozenset(
        required_guards(store, rhs0)
    )
    defined_required = orig_required
    orig_unresolved = frozenset(g for g in orig_required if not guard_implied(store, g, A))
    orig_labels = tuple(sorted({guard_label(store, g) for g in orig_unresolved}))

    # 1. Direct symbolic proof using symbols refined by the assumptions.
    direct_cache: dict[int, sp.Expr] = {}
    direct_equal, direct_method, direct_diff = _difference_zero(
        to_sympy(store, lhs0, direct_cache, A), to_sympy(store, rhs0, direct_cache, A)
    )

    if direct_equal:
        # Defensive sanity check only: the exact symbolic identity is already
        # proved with assumption-refined real symbols, so probe a small number
        # of exact points instead of the full witness grid.
        witness = _find_counterexample(
            store, lhs0, rhs0, names, A, defined_required, min(max_points, 12)
        )
        if witness is not None:
            point, dstr, wmethod = witness
            return EquivalenceReport(
                "refuted",
                orig_labels,
                (),
                point,
                dstr,
                f"{wmethod}; symbolic proof contradicted",
                True,
            )
        if not orig_unresolved:
            return EquivalenceReport("valid", (), (), {}, "", direct_method)
        return EquivalenceReport("conditional", orig_labels, (), {}, "", direct_method)

    # 2. Guarded extension for log/sqrt identities that need explicit side conditions.
    ext_guards: set[Guard] = set()
    lhs_e = _guarded_extension(store, lhs0, ext_guards)
    rhs_e = _guarded_extension(store, rhs0, ext_guards)
    required = set(orig_required) | set(ext_guards)
    required |= set(required_guards(store, lhs_e)) | set(required_guards(store, rhs_e))
    unresolved = frozenset(g for g in required if not guard_implied(store, g, A))
    unresolved_labels = tuple(sorted({guard_label(store, g) for g in unresolved}))
    ext_labels = tuple(sorted({guard_label(store, g) for g in ext_guards}))

    if lhs_e == lhs0 and rhs_e == rhs0:
        equal, eq_method, diff = direct_equal, direct_method, direct_diff
    else:
        sym_cache: dict[int, sp.Expr] = {}
        equal, eq_method, diff = _difference_zero(
            to_sympy(store, lhs_e, sym_cache, A), to_sympy(store, rhs_e, sym_cache, A)
        )
    diff_str = "" if equal else str(diff)

    if equal:
        if not unresolved:
            return EquivalenceReport("valid", (), ext_labels, {}, "", eq_method)
        # A counterexample on the original defined domain refutes conditional validity.
        witness = _find_counterexample(
            store, lhs0, rhs0, names, A, defined_required, max_points
        )
        if witness is not None:
            point, dstr, wmethod = witness
            return EquivalenceReport(
                "refuted",
                unresolved_labels,
                ext_labels,
                point,
                dstr,
                f"{wmethod}; equality_only_under_stronger_guards={eq_method}",
                True,
            )
        return EquivalenceReport(
            "conditional", unresolved_labels, ext_labels, {}, "", eq_method
        )

    # 3. No identity found: search for a defined-domain unequal witness.
    witness = _find_counterexample(store, lhs0, rhs0, names, A, defined_required, max_points)
    if witness is not None:
        point, dstr, wmethod = witness
        return EquivalenceReport(
            "refuted",
            unresolved_labels,
            ext_labels,
            point,
            dstr,
            f"{wmethod}; proof_attempt={eq_method}",
            True,
        )
    return EquivalenceReport(
        "unknown",
        unresolved_labels,
        ext_labels,
        {},
        diff_str,
        f"no_identity_no_witness; proof_attempt={eq_method}",
        False,
    )


def key_equivalence(store: Store, lhs: int, rhs: int) -> bool:
    """Identical canonical syntax only. Does not certify domain totality."""
    return store.get(lhs).sexp == store.get(rhs).sexp


def sympy_naive_equivalence(store: Store, lhs: int, rhs: int) -> bool:
    """Domain-naive baseline mirroring ``simplify(lhs - rhs) == 0``.

    Symbols are declared real, but definedness is not tracked: identities such
    as ``1/x * x = 1`` are reported as unconditional if SymPy cancels them.
    """
    lhs_sp = to_sympy(store, lhs)
    rhs_sp = to_sympy(store, rhs)
    try:
        if sp.simplify(lhs_sp - rhs_sp) == 0:
            return True
    except Exception:
        pass
    try:
        return bool(sp.cancel(sp.together(lhs_sp - rhs_sp)) == 0)
    except Exception:
        return False
