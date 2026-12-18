import json
from dataclasses import asdict

import pytest

from blackstar.sentinel_v3 import (
    Context,
    Derivation,
    Step,
    check,
    verify,
    verify_derivation,
    verify_step,
)
from blackstar.sentinel_v3.types import Outcome as O
from blackstar.verification import verify as legacy


def test_domain_sensitive_cancellation():
    condition = verify("(x**2-1)/(x-1)", "x+1")
    assert condition.outcome == O.ASSUMPTION_DEPENDENT
    assert condition.obligations == ("x - 1 != 0",)
    assert verify("(x**2-1)/(x-1)", "x+1", Context(nonzero=("x-1",))).outcome == O.VERIFIED
    assert verify("1/(1/x)", "x").outcome == O.ASSUMPTION_DEPENDENT
    assert verify("0*(1/x)", "0").outcome == O.ASSUMPTION_DEPENDENT
    assert verify("1+1/(x-x)", "0").outcome == O.DOMAIN_VIOLATION
    assert verify("x/x", "1", Context(nonzero=("x",))).outcome == O.VERIFIED
    assert legacy("1", "1", {}).version == "sentinel-2"


def test_principal_real_root_and_piecewise():
    assert verify("sqrt(x**2)", "abs(x)").outcome == O.VERIFIED
    assert verify("sqrt(x**2)", "x").outcome == O.CONTRADICTED
    assert verify("sqrt(x**2)", "-x", Context(negative=("x",))).outcome == O.VERIFIED
    assert verify("sqrt(x)**2", "x").outcome == O.ASSUMPTION_DEPENDENT
    assert verify("sqrt(-9)", "3*I", Context(domain="complex")).outcome == O.VERIFIED
    assert verify("sqrt(-9)", "3").outcome == O.DOMAIN_VIOLATION
    assert verify("abs(x)", "x if x>=0 else -x").outcome == O.VERIFIED
    assert verify("0 if x>=0 else 1", "0 if x>0 else 1").outcome == O.CONTRADICTED
    assert (
        verify("0 if x>=0 else 1", "0 if x>0 else 1", Context(nonzero=("x",))).outcome
        == O.VERIFIED
    )


@pytest.mark.parametrize(
    "domain,equation,answers",
    [
        ("integer", "2*x=3", []),
        ("real", "2*x=3", ["3/2"]),
        ("complex", "x**2=-9", ["3*I", "-3*I"]),
        ("real", "x**2=-9", []),
        ("real", "x**3-x=0", ["1", "0", "-1"]),
        ("real", "sqrt(x+2)=x", ["2"]),
        ("real", "(x**2-1)/(x-1)=0", ["-1"]),
    ],
)
def test_complete_solution_sets(domain, equation, answers):
    result = check(
        {
            "check": "solution_set",
            "reference": equation,
            "solutions": answers,
            "context": {"domain": domain},
        }
    )
    assert result.outcome == O.VERIFIED
    assert result.relation == "complete_solution_set"


def test_implication_and_lost_solutions():
    report = verify_step(Step("x*(x-1)=0", "x-1=0", "divide", operand="x"))
    assert report.missing == ("0",) and report.relation == "sufficient"
    assert report.outcome == O.INCOMPLETE_SOLUTION
    assert (
        verify_step(Step("x=3", "x**2=9", "power", operand="2")).outcome
        == O.EXTRANEOUS_SOLUTION
    )
    one_way = verify_step(Step("x=3", "x**2=9", "power", operand="2", claim="implies"))
    assert one_way.outcome == O.VERIFIED and one_way.extraneous == ("-3",)
    assert one_way.relation == "necessary" and one_way.obligations
    assert (
        verify_step(Step("x=3", "x**2=9", "rearrange", claim="implied_by")).outcome
        != O.VERIFIED
    )
    assert (
        verify_step(Step("x**2=9", "x=3", "rearrange"), Context(positive=("x",))).outcome
        == O.VERIFIED
    )
    assert verify_step(Step("x=1", "1=1", "divide", operand="x")).outcome != O.VERIFIED


def test_transformations_must_match():
    assert verify_step(Step("x=3", "x+2=5", "add", operand="1")).outcome == O.CONTRADICTED
    assert verify_step(Step("x+2=5", "x=3", "subtract", operand="2")).outcome == O.VERIFIED
    assert verify_step(Step("x=3", "2*x=6", "multiply", operand="2")).outcome == O.VERIFIED
    assert verify_step(Step("x**2", "abs(x)", "root", operand="2")).outcome == O.VERIFIED
    assert (
        verify_step(Step("x**2+1", "17", "substitute", substitutions={"x": "-4"})).outcome
        == O.VERIFIED
    )
    step = Step("x+1", "1", "substitute", substitutions={"x": "0"})
    assert verify_step(step, Context(nonzero=("x",))).outcome == O.DOMAIN_VIOLATION
    newton = Step("F=m*a", "a=F/m", "rearrange", variable="a")
    symbols = {"F": "N", "m": "kg", "a": "m/s^2"}
    assert verify_step(newton, Context(symbols)).outcome == O.ASSUMPTION_DEPENDENT
    assert verify_step(newton, Context(symbols, positive=("m",))).outcome == O.VERIFIED


def test_calculus_and_dependencies():
    xy = {"x": "1", "y": "1"}
    dependent = Context(xy, dependencies={"y": ("x",)})
    assert (
        verify("y", "x*y", dependent, operation="derivative").outcome == O.ASSUMPTION_DEPENDENT
    )
    assert verify("y", "x*y", Context(xy), operation="derivative").outcome == O.VERIFIED
    assert verify("x**2+2", "2*x", operation="primitive").outcome == O.VERIFIED
    context = Context({"x": "1", "C": "1"})
    assert verify("x**2+2", "2*x", context, "general_integral").outcome == O.INCOMPLETE_SOLUTION
    assert verify("x**2+C", "2*x", context, "general_integral").outcome == O.VERIFIED
    assert verify("x**2+C*x", "2*x", context, "general_integral").outcome != O.VERIFIED
    assert (
        verify("7", "2*x", operation="definite_integral", bounds=["3", "4"]).outcome
        == O.VERIFIED
    )
    assert verify("2", "(x**2-1)/(x-1)", operation="limit", at="1").outcome == O.VERIFIED


def test_stepwise_audit_records_bad_middle_and_disconnect():
    start = "(x+1)**2"
    bad = "x**2+x+1"
    end = "1+2*x+x**2"
    proof = Derivation(
        "expand",
        start,
        (Step(start, bad, "expand", "binomial"), Step(bad, end, "simplify", "collect")),
    )
    report = verify_derivation(proof)
    assert report.outcome == O.CONTRADICTED
    assert report.derivation["steps"][0]["report"]["outcome"] == O.CONTRADICTED
    assert json.loads(json.dumps(asdict(report)))["derivation"]["expression"] == start
    partial = verify_derivation(
        Derivation("expand", start, (Step(start, end, "expand"), Step("x", "x", "identity")))
    )
    assert partial.outcome == O.PARTIALLY_VERIFIED


@pytest.mark.parametrize(
    "source",
    [
        None,
        5,
        "x.__class__",
        "__import__('sys')",
        "x[0]",
        "(lambda:1)()",
        "sympy.exp(1)",
        "x**(10**8)",
        "((2**20)**20)**20",
        "x**0.5",
        "(1+x)**20",
        "x+𝑥",
        "1" * 257,
        "x #x",
        "[x for x in y]",
        "True",
        "x**(1/9999)",
    ],
)
def test_restricted_grammar(source):
    assert verify(source, "1").outcome == O.UNSUPPORTED


def test_unproven_complex_branch_and_assumptions():
    assert (
        verify(
            "x**(-1/2)/2", "sqrt(x)", Context(domain="complex", nonzero=("x",)), "derivative"
        ).outcome
        == O.ASSUMPTION_DEPENDENT
    )
    assert (
        verify("x**(-1/2)/2", "sqrt(x)", Context(positive=("x",)), "derivative").outcome
        == O.VERIFIED
    )
    assert (
        verify("0", "0", Context(nonzero=("(x+1)**2-x*x-2*x-1",))).outcome == O.DOMAIN_VIOLATION
    )
    assert (
        check({"check": "residual", "values": [1], "conditioning": -1}).outcome == O.UNSUPPORTED
    )


def test_worker_guards():
    from blackstar.sentinel_v3.isolation import isolated

    request = {"check": "identity", "candidate": "x", "reference": "x"}
    assert isolated(request, timeout=30)["outcome"] == "VERIFIED"
    assert isolated(request, timeout=0.001)["outcome"] == "INCONCLUSIVE"
    assert isolated(request | {"candidate": "x" * 70000})["outcome"] == "INCONCLUSIVE"


def test_root_sets_against_integer_enumeration():
    # All generated roots lie inside the enumerated interval. No symbolic oracle here.
    for a in range(-4, 5):
        for b in range(-3, 4):
            constant = a * b
            linear = -a - b
            true = {str(i) for i in range(-8, 9) if i * i + linear * i + constant == 0}
            base = {"check": "solution_set", "reference": f"x**2+({linear})*x+({constant})=0"}
            assert check(base | {"solutions": sorted(true)}).outcome == O.VERIFIED
            assert (
                check(base | {"solutions": [*sorted(true), "17"]}).outcome
                == O.EXTRANEOUS_SOLUTION
            )


def test_nonzero_polynomial_cannot_be_evaded_by_sampling_roots():
    assert verify("(x+2)*(x+1)*x*(x-1)*(x-2)", "0").outcome == O.CONTRADICTED


def test_unsupported_is_not_a_failed_proof():
    assert verify("Gamma(x+1)", "x*Gamma(x)").outcome == O.UNSUPPORTED
    assert verify("exp(x)", "sin(x)**2+cos(x)**2").outcome != O.VERIFIED
    assert verify("sin(x)**2+cos(x)**2", "1").outcome == O.VERIFIED


def test_intermediate_domain_is_independent_of_simplified_endpoints():
    step = Step("x=x", "1=1", "divide", operand="x")
    result = verify_step(step)
    assert result.outcome == O.PARTIALLY_VERIFIED and result.missing == ("0",)
    assert verify_step(step, Context(nonzero=("x",))).outcome == O.VERIFIED
    assert verify_step(Step("x=1", "2*x=2", "factor")).outcome == O.CONTRADICTED
    assert verify_step(Step("x**2-1=0", "(x+1)*(x-1)=0", "factor")).outcome == O.VERIFIED
    assert verify_step(Step("x**2-1=0", "x**2-1=0", "factor")).outcome == O.PARTIALLY_VERIFIED


def test_symbolic_restriction_and_syntactically_distinct_root():
    step = Step("x", "y", "substitute", substitutions={"x": "y"})
    xy = {"x": "1", "y": "1"}
    assert verify_step(step, Context(xy, nonzero=("x",))).outcome == O.ASSUMPTION_DEPENDENT
    assert verify_step(step, Context(xy, nonzero=("x", "y"))).outcome == O.VERIFIED
    assert (
        check(
            {
                "check": "solution_set",
                "reference": "x=1",
                "solutions": ["cos(pi/7)**2+sin(pi/7)**2"],
            }
        ).outcome
        == O.VERIFIED
    )
