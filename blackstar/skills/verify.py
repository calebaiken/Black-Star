"""Independent replay verification for skill derivations.

The verifier parses the certificate expressions into a *fresh* MIR store and
checks each step from first principles:

* equivalence-preserving rewrites are checked with guard-aware MIR equivalence
  under the accumulated domain assumptions;
* differentiation is recomputed with SymPy and compared to the claimed result;
* substitution is recomputed structurally.

Engine success flags and engine node ids are never accepted as evidence.  The
final conclusion must be equivalent to the target under the accumulated
assumptions; guards not discharged by the problem assumptions are reported as
residual (conditional) assumptions.
"""
# ruff: noqa: BLE001, S112

from __future__ import annotations

import re
from dataclasses import dataclass, replace

import sympy as sp

from ..mir import Assumptions, Guard, Store, equivalence, guard_implied, parse
from ..mir.guards import guard_label, sympy_symbol, to_sympy, undischarged_guards
from .rules import PURE_RULES


@dataclass(frozen=True)
class ProofStep:
    rule: str
    before: str
    after: str
    guards: tuple[str, ...] = ()
    var: str | None = None
    target: str | None = None
    replacement: str | None = None
    macro: str | None = None
    address: tuple[int, ...] = ()


@dataclass(frozen=True)
class Verification:
    ok: bool
    kind: str
    status: str
    detail: str
    assumptions: Assumptions
    guards_added: tuple[str, ...] = ()
    obligations: tuple[str, ...] = ()
    step_reports: tuple[dict, ...] = ()
    residual_guards: tuple[str, ...] = ()
    total: bool = False
    final: str = ""


def _add_guards(store: Store, assumptions: Assumptions, guards: tuple[str, ...]):
    added: list[str] = []
    excluded = set(assumptions.excluded)
    for label in guards:
        try:
            nid = parse(store, label)
        except Exception:
            return None, (), f"malformed guard expression {label!r}"
        value = to_sympy(store, nid, assumptions=assumptions)
        if value.is_zero is True or value.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
            return None, (), f"impossible nonzero guard {label!r}"
        canonical = store.render(nid)
        if canonical not in excluded:
            excluded.add(canonical)
            added.append(canonical)
    if not added:
        return assumptions, (), None
    return replace(assumptions, excluded=frozenset(excluded)), tuple(added), None


def _eq_zero(expected: sp.Expr, actual: sp.Expr) -> tuple[bool, str]:
    diff = expected - actual
    if diff == 0:
        return True, "exact_zero"
    for name, fn in (
        ("together", lambda: sp.cancel(sp.together(diff))),
        ("expand", lambda: sp.expand(diff)),
        ("simplify", lambda: sp.simplify(diff)),
    ):
        try:
            if fn() == 0:
                return True, name
        except Exception:
            continue
    return False, "not_zero"


def verify_primitive(
    store: Store,
    before: int,
    *,
    rule: str,
    after: int,
    assumptions: Assumptions,
    var: str | None = None,
    target: str | None = None,
    replacement: str | None = None,
    guards: tuple[str, ...] = (),
) -> Verification:
    """Verify one primitive transformation (rewrite, derivative or substitute)."""
    store.get(after)
    a2, added, error = _add_guards(store, assumptions, guards)
    if error is not None or a2 is None:
        return Verification(False, rule, "malformed", error or "bad guard", assumptions)
    if rule in PURE_RULES:
        report = equivalence(store, before, after, a2)
        ok = report.status == "valid"
        return Verification(
            ok,
            "rewrite",
            report.status,
            report.method,
            a2,
            guards_added=added,
            obligations=tuple(report.obligations),
        )
    if rule == "differentiate":
        if var is None:
            return Verification(False, "derivative", "malformed", "variable required", a2)
        try:
            sym = sympy_symbol(var, a2)
            base = to_sympy(store, before, assumptions=a2)
            actual = to_sympy(store, after, assumptions=a2)
            expected = sp.diff(base, sym)
            equal, method = _eq_zero(expected, actual)
            und_after = undischarged_guards(store, after, a2)
            und_before = undischarged_guards(store, before, a2)
        except Exception as exc:  # pragma: no cover - defensive verifier path
            return Verification(False, "derivative", "error", str(exc), a2)
        ok = equal and not und_after and not und_before
        detail = method
        if not equal:
            detail = "derivative mismatch"
        elif und_after or und_before:
            detail = "undischarged domain guard"
        return Verification(
            ok,
            "derivative",
            "valid" if ok else "invalid",
            detail,
            a2,
            guards_added=added,
            obligations=tuple(guard_label(store, guard) for guard in (*und_after, *und_before)),
        )
    if rule == "substitute":
        if target is None or replacement is None:
            return Verification(
                False, "substitute", "malformed", "target and replacement required", a2
            )
        try:
            repl_nid = parse(store, replacement)
            # Independent of the search engine's recursive substitution. Match
            # complete MIR identifiers and preserve the replacement's precedence.
            store.var(target)
            text = re.sub(
                rf"\b{re.escape(target)}\b(?!\()",
                f"({store.render(repl_nid)})",
                store.render(before),
            )
            expected = parse(store, text)
            und = [
                g
                for nid in (before, repl_nid, after)
                for g in undischarged_guards(store, nid, a2)
            ]
        except Exception as exc:
            return Verification(False, "substitute", "error", str(exc), a2)
        ok = expected == after and not und
        detail = "exact substitution" if expected == after else "substitution mismatch"
        if expected == after and und:
            detail = "substitution introduces undischarged domain guard"
        return Verification(
            ok,
            "substitute",
            "valid" if ok else "invalid",
            detail,
            a2,
            guards_added=added,
            obligations=tuple(guard_label(store, guard) for guard in und),
        )
    return Verification(False, "unknown", "unsupported", f"unknown rule {rule!r}", a2)


def verify_trace(
    source: str,
    target: str,
    steps: tuple[ProofStep, ...] | list[ProofStep],
    assumptions: Assumptions | None = None,
    *,
    variable: str | None = None,
    substitutions: tuple[tuple[str, str], ...] = (),
) -> Verification:
    """Replay a complete proof-carrying derivation from explicit strings."""
    assumptions = assumptions or Assumptions()
    store = Store()
    try:
        current = parse(store, source)
        goal = parse(store, target)
        pending = [(name, parse(store, expr)) for name, expr in substitutions]
    except Exception as exc:
        return Verification(False, "replay", "malformed", str(exc), assumptions)
    active = assumptions
    reports: list[dict] = []
    added_guards: list[str] = []
    for index, step in enumerate(steps):
        try:
            before = parse(store, step.before)
            after = parse(store, step.after)
            # A certificate cannot choose its own differentiation variable or
            # supply an arbitrary assignment that makes the goal true.
            if step.rule == "differentiate":
                if variable is None or step.var != variable:
                    return Verification(
                        False, "replay", "unauthorized", "unexpected derivative", active
                    )
                variable = None
            if step.rule == "substitute":
                pair = (step.target, parse(store, step.replacement or ""))
                if pair not in pending:
                    return Verification(
                        False, "replay", "unauthorized", "unexpected substitution", active
                    )
                pending.remove(pair)
        except Exception as exc:
            return Verification(False, "replay", "malformed", f"step {index}: {exc}", active)
        if before != current:
            return Verification(
                False,
                "replay",
                "discontinuous",
                f"step {index} does not start from the previous result",
                active,
                step_reports=tuple(reports),
            )
        check = verify_primitive(
            store,
            before,
            rule=step.rule,
            after=after,
            assumptions=active,
            var=step.var,
            target=step.target,
            replacement=step.replacement,
            guards=step.guards,
        )
        reports.append(
            {
                "index": index,
                "rule": step.rule,
                "macro": step.macro,
                "address": list(step.address),
                "ok": check.ok,
                "status": check.status,
                "detail": check.detail,
                "guards": list(step.guards),
            }
        )
        if not check.ok:
            return Verification(
                False,
                "replay",
                "step_invalid",
                f"step {index} ({step.rule}): {check.detail}",
                check.assumptions,
                guards_added=tuple(added_guards),
                obligations=check.obligations,
                step_reports=tuple(reports),
            )
        active = check.assumptions
        added_guards.extend(g for g in check.guards_added if g not in added_guards)
        current = after
    if variable is not None or pending:
        return Verification(False, "replay", "incomplete", "required operation missing", active)
    goal_report = equivalence(store, current, goal, active)
    goal_ok = goal_report.status == "valid"
    reports.append(
        {
            "index": len(steps),
            "rule": "conclusion",
            "ok": goal_ok,
            "status": goal_report.status,
            "detail": goal_report.method,
        }
    )
    if not goal_ok:
        return Verification(
            False,
            "replay",
            "conclusion_invalid",
            f"final expression is not equivalent under assumptions: {goal_report.status}",
            active,
            guards_added=tuple(added_guards),
            obligations=tuple(goal_report.obligations),
            step_reports=tuple(reports),
            final=store.render(current),
        )
    # residual guards are those introduced along the proof and not entailed by
    # the problem assumptions alone.
    residual: list[str] = []
    for label in added_guards:
        label_nid = parse(store, label)
        guard = Guard("!=0", label_nid)
        if not guard_implied(store, guard, assumptions):
            residual.append(label)
    # The final equivalence itself must not rely on unresolved obligations: if
    # it returned valid, all obligations were discharged by active assumptions;
    # guards in ``residual`` are exactly the additional domain restrictions.
    return Verification(
        True,
        "replay",
        "verified",
        "all steps and conclusion independently replayed",
        active,
        guards_added=tuple(added_guards),
        residual_guards=tuple(residual),
        total=not residual,
        step_reports=tuple(reports),
        final=store.render(current),
    )


__all__ = ["ProofStep", "Verification", "verify_primitive", "verify_trace"]
