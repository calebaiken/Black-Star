"""Verify the claimed manipulation as well as its effect on a solution set."""

import ast
from dataclasses import asdict, replace

import sympy as sp

from .equations import compare_sets, equation, solve
from .grammar import combine, raise_to, same_units, tree
from .identities import allowed, calculus, compare, polynomial_truth
from .types import Evidence, Refusal, Report, require
from .types import Outcome as O

ARITHMETIC = {"add": "+", "subtract": "-", "multiply": "*", "divide": "/"}
IDENTITY = ("factor", "expand", "simplify", "rearrange", "identity", "piecewise")


def apply(scope, term, operation, operand):
    if operation in ARITHMETIC:
        return combine(term, operand, ARITHMETIC[operation])
    require(
        operation in ("power", "root")
        and operand.value.is_Integer
        and 1 <= operand.value <= 12
        and not operand.guards
        and not any(operand.dimension.powers),
        "positive literal power or root index required",
    )
    return raise_to(
        term, operand.value if operation == "power" else 1 / operand.value, scope.real
    )


def substitutions(scope, items, term):
    require(isinstance(items, dict) and 0 < len(items) <= 8, "substitution map required")
    result = {key: scope.parse(text) for key, text in items.items()}
    replacements = {scope.variable(key).value: t.value for key, t in result.items()}
    for key, value in result.items():
        original = scope.variable(key)
        same_units(original, value)
        if original.value != value.value:
            scope.check_dependencies(term, key)
        if not allowed(scope, original.value, value.value, replacements):
            raise Refusal("substitution violates the original assumptions", O.DOMAIN_VIOLATION)
    return result


def requested_form(operation, text):
    if operation not in ("factor", "expand"):
        return True
    root = tree(text)
    if operation == "factor":
        return isinstance(root, ast.BinOp) and isinstance(root.op, (ast.Mult, ast.Pow))
    return not any(
        isinstance(n, ast.BinOp)
        and isinstance(n.op, (ast.Mult, ast.Pow))
        and any(
            isinstance(v, ast.BinOp) and isinstance(v.op, (ast.Add, ast.Sub))
            for v in (n.left, n.right)
        )
        for n in ast.walk(root)
    )


def check_equation(scope, step):
    before = equation(step.previous, scope)
    after = equation(step.result, scope)
    op = step.transformation
    transformed = None
    if op in (*ARITHMETIC, "power", "root"):
        operand = scope.parse(step.operand)
        transformed = tuple(apply(scope, t, op, operand) for t in before)
        for computed, submitted in zip(transformed, after):
            # Retain singularities for the domain/solution check below.
            result = compare(
                scope, replace(computed, guards=()), replace(submitted, guards=()), "step"
            )
            if result.outcome != O.VERIFIED:
                return replace(
                    result, detail="could not establish the stated operation on both sides"
                )
        if scope.unresolved(operand):
            raise Refusal(
                "operand not defined on the declared domain",
                O.ASSUMPTION_DEPENDENT,
                map(str, scope.unresolved(operand)),
            )
    elif op not in IDENTITY:
        raise Refusal("unsupported equation transformation")
    elif op != "rearrange":
        # Factoring, expanding and simplifying are identities on each side.
        for old, new in zip(before, after):
            result = compare(scope, old, new, "step")
            if result.outcome != O.VERIFIED:
                return result
        if not requested_form(op, step.result.split("=")[0]):
            return replace(
                result,
                outcome=O.PARTIALLY_VERIFIED,
                obligations=("show the requested form on the left",),
            )
    try:
        original = solve(scope, before, step.variable)
        submitted = solve(scope, after, step.variable)
    except Refusal as exc:
        if exc.outcome != O.UNSUPPORTED or op not in IDENTITY:
            raise
        # Parameterized rearrangements, e.g. F=m*a to a=F/m.
        old = combine(*before, "-")
        new = combine(*after, "-")
        var = scope.variable(step.variable).value
        scale = sp.diff(new.value, var)
        factor = sp.diff(old.value, var)
        require(
            scale != 0 and factor != 0 and not (scale.has(var) or factor.has(var)),
            "require two linear equations in the subject",
        )
        require(
            polynomial_truth(old.value * scale - new.value * factor) is True,
            "parameterized relation unproved",
        )
        guards = [str(g) for g in scope.unresolved(old, new)]
        for multiplier in (scale, factor):
            if multiplier.is_zero is not False and not any(
                multiplier in (x, -x) for x in scope.excluded
            ):
                guards.append(f"{multiplier} != 0")
        return Report(
            O.ASSUMPTION_DEPENDENT if guards else O.VERIFIED,
            "step",
            "linear residuals proportional",
            "conditional_equivalence" if guards else "logical_equivalence",
            evidence=(Evidence("linear coefficients", f"{factor} and {scale}"),),
            obligations=tuple(dict.fromkeys(guards)),
        )
    comparison = compare_sets(original, submitted, step.claim)
    if (
        comparison.outcome == O.VERIFIED
        and transformed is not None
        and scope.unresolved(*transformed)
    ):
        # A simplified final equation can silently reintroduce points where the
        # stated operation never existed. The intermediate line must be valid too.
        intermediate = solve(scope, transformed, step.variable)
        lost = original.minus(intermediate)
        if lost:
            return replace(
                comparison,
                outcome=O.PARTIALLY_VERIFIED,
                detail="the intermediate operation excludes original solutions",
                missing=lost.describe(),
                obligations=(*comparison.obligations, "check excluded points separately"),
            )
    return comparison


def step_report(scope, step):
    require(
        isinstance(step.previous, str)
        and isinstance(step.result, str)
        and isinstance(step.justification, str)
        and len(step.justification) <= 512,
        "expected expression strings and short justification",
    )
    op = step.transformation
    require(
        step.claim in ("equivalent", "implies", "implied_by"), "unknown implication direction"
    )
    if "=" in step.previous.replace("<=", "").replace(">=", ""):
        return check_equation(scope, step)
    require(step.claim == "equivalent", "directional claims require equations")
    if op in ("differentiate", "integrate", "general_integral"):
        check = {"differentiate": "derivative", "integrate": "primitive"}.get(op, op)
        return calculus(scope, check, step.result, step.previous, step.variable)
    term = scope.parse(step.previous)
    target = scope.parse(step.result)
    if op in IDENTITY:
        result = compare(scope, term, target, "step")
        if result.outcome == O.VERIFIED and not requested_form(op, step.result):
            return replace(
                result,
                outcome=O.PARTIALLY_VERIFIED,
                obligations=("show the requested form",),
            )
        return result
    if op == "substitute":
        term = scope.parse(step.previous, substitutions(scope, step.substitutions, term))
    else:
        term = apply(scope, term, op, scope.parse(step.operand))
    return compare(scope, term, target, "step", "result_of_operation")


def derivation_report(proof, checker):
    require(
        isinstance(proof.problem, str) and 0 < len(proof.problem) <= 1024,
        "original problem required",
    )
    require(
        isinstance(proof.expression, str) and len(proof.expression) <= 256,
        "invalid starting expression",
    )
    require(
        isinstance(proof.steps, (tuple, list)) and 0 < len(proof.steps) <= 32,
        "expected 1..32 steps",
    )
    previous = proof.expression
    records = []
    unresolved = []
    failures = []
    for i, step in enumerate(proof.steps, 1):
        if previous != step.previous:
            result = Report(
                O.INCONCLUSIVE,
                "step",
                "step is disconnected",
                obligations=("connect to the preceding line",),
            )
        else:
            result = checker(step, proof.context)
        if result.outcome != O.VERIFIED:
            failures.append((i, result))
        unresolved.extend(f"step {i}: {ob}" for ob in result.obligations)
        records.append({**asdict(step), "report": result.to_dict()})
        previous = step.result
    status = O.VERIFIED
    detail = "all declared transformations checked"
    if failures:
        hard = [
            r
            for r in failures
            if r[1].outcome
            in (
                O.CONTRADICTED,
                O.DOMAIN_VIOLATION,
                O.DIMENSIONALLY_INCONSISTENT,
                O.EXTRANEOUS_SOLUTION,
                O.INCOMPLETE_SOLUTION,
            )
        ]
        index, first = (hard or failures)[0]
        detail = f"step {index}: {first.detail}"
        status = (
            first.outcome if hard or len(failures) == len(records) else O.PARTIALLY_VERIFIED
        )
    elif unresolved:
        detail = "implications checked, solution-set obligations remain"
        status = O.PARTIALLY_VERIFIED
    return Report(
        status,
        "derivation",
        detail,
        evidence=(
            Evidence(
                "step audit", f"{len(records) - len(failures)} of {len(records)} verified"
            ),
        ),
        obligations=tuple(unresolved),
        derivation={
            "problem": proof.problem,
            "expression": proof.expression,
            "context": asdict(proof.context),
            "steps": records,
        },
    )
