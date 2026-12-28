"""SENTINEL v3. Prefer check() for declarative local requests. No code is evaluated."""

from dataclasses import asdict, replace

from ..sentinel import DimensionError
from . import physical
from .equations import solution_set
from .grammar import Scope
from .identities import calculus, compare
from .steps import derivation_report, step_report
from .types import (
    VERSION,
    Context,
    Derivation,
    Evidence,
    Outcome,
    Refusal,
    Report,
    Step,
    require,
)
from .units import conversion, convert, natural

__all__ = [
    "VERSION",
    "Context",
    "Derivation",
    "Evidence",
    "Outcome",
    "Report",
    "Step",
    "check",
    "convert",
    "verify",
    "verify_derivation",
    "verify_step",
]


def _dispatch(scope, kind, args):
    if kind == "step":
        return step_report(scope, Step(**args))
    if kind == "derivation":
        require(
            set(args) == {"problem", "expression", "steps"}
            and isinstance(args["steps"], (tuple, list))
            and len(args["steps"]) <= 32,
            "invalid derivation fields",
        )
        steps = tuple(Step(**s) for s in args["steps"])
        return derivation_report(
            Derivation(args["problem"], args["expression"], steps, scope.context), verify_step
        )
    if kind == "identity":
        require(set(args) == {"candidate", "reference"}, "expected candidate and reference")
        return compare(scope, scope.parse(args["candidate"]), scope.parse(args["reference"]))
    if kind == "solution_set":
        return solution_set(scope, **args)
    if kind in ("derivative", "primitive", "definite_integral", "general_integral", "limit"):
        return calculus(scope, kind, **args)
    if kind == "conversion":
        return conversion(**args)
    if kind == "natural":
        return natural(**args)
    if kind == "ode":
        return physical.ode(scope, **args)
    if kind == "pde":
        require("kind" not in args, "reserved field")
        return physical.differential(scope, **args)
    if kind == "symmetry":
        return physical.symmetry(scope, **args)
    numerical = {
        "balance": physical.balance,
        "residual": physical.residual,
        "convergence": physical.convergence,
        "probability": physical.probability,
    }
    if kind in numerical:
        require("conditioning" not in args, "reserved field")
        return numerical[kind](**args)
    raise Refusal("unknown check")


def check(claim):
    """Accept a bounded dictionary and return a report even for unsupported input."""
    kind = "request"
    assumptions = ()
    try:
        require(isinstance(claim, dict) and len(claim) <= 16, "expected a claim object")
        args = claim.copy()
        value = args.pop("check", None)
        require(isinstance(value, str) and len(value) <= 32, "check name required")
        kind = value
        scope = Scope(Context(**args.pop("context", {})))
        assumptions = scope.assumptions()
        report = _dispatch(scope, kind, args)
        return replace(report, assumptions=(*assumptions, *report.assumptions))
    except Refusal as exc:
        return Report(
            exc.outcome, kind, str(exc), obligations=exc.obligations, assumptions=assumptions
        )
    except DimensionError as exc:
        return Report(
            Outcome.DIMENSIONALLY_INCONSISTENT, kind, str(exc), assumptions=assumptions
        )
    except (ValueError, TypeError, ArithmeticError, RecursionError, NotImplementedError):
        return Report(
            Outcome.UNSUPPORTED,
            kind,
            "invalid fields or unsupported symbolic operation",
            assumptions=assumptions,
        )


def verify(candidate, reference, context=None, operation="identity", **options):
    return check(
        {
            "check": operation,
            "candidate": candidate,
            "reference": reference,
            "context": asdict(context or Context()),
            **options,
        }
    )


def verify_step(step, context=None):
    return check({"check": "step", "context": asdict(context or Context()), **asdict(step)})


def verify_derivation(derivation):
    return check({"check": "derivation", **asdict(derivation)})
