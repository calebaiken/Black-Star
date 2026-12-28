"""Exploratory cases added after the original template benchmark was opened."""

import pytest

from blackstar.sentinel_v3 import Context, Step, check, verify_step
from blackstar.sentinel_v3 import Outcome as O

XY = {"x": "1", "y": "1"}
DEPENDENT = {"symbols": XY, "dependencies": {"y": ["x"]}}


def test_reflection_and_substitution_need_a_dependency_rule():
    # Both y=x (odd) and y=x^2 (even) are compatible with the dependency.
    reflection = {"check": "symmetry", "candidate": "y", "context": DEPENDENT}
    for parity in ("even", "odd"):
        assert check({**reflection, "parity": parity}).outcome == O.ASSUMPTION_DEPENDENT
    assert check({**reflection, "context": {"symbols": XY}}).outcome == O.VERIFIED
    assert check({**reflection, "candidate": "x**2"}).outcome == O.VERIFIED
    step = Step("x+y", "1+y", "substitute", substitutions={"x": "1"})
    assert verify_step(step, Context(**DEPENDENT)).outcome == O.ASSUMPTION_DEPENDENT
    assert verify_step(step, Context(XY)).outcome == O.VERIFIED
    indirect = {"symbols": {**XY, "z": "1"}, "dependencies": {"y": ["z"], "z": ["x"]}}
    assert check({**reflection, "context": indirect}).outcome == O.ASSUMPTION_DEPENDENT


def test_simultaneous_replacements_preserve_the_entire_exclusion():
    ctx = Context(XY, nonzero=("x-y",))
    swap = Step("x-y", "y-x", "substitute", substitutions={"x": "y", "y": "x"})
    assert verify_step(swap, ctx).outcome == O.VERIFIED
    same = Step("x-y", "0", "substitute", substitutions={"x": "3", "y": "3"})
    assert verify_step(same, ctx).outcome == O.DOMAIN_VIOLATION
    unknown = Step("x-y", "1-y", "substitute", substitutions={"x": "1"})
    assert verify_step(unknown, ctx).outcome == O.ASSUMPTION_DEPENDENT


@pytest.mark.parametrize(
    "ctx,bad",
    [
        ({"positive": ["x"]}, "-1"),
        ({"domain": "integer"}, "1/2"),
        ({"nonzero": ["x"]}, "0"),
        ({"nonzero": ["x-2"]}, "2"),
    ],
)
def test_extraneous_points_in_cofinite_sets(ctx, bad):
    claim = {"check": "solution_set", "context": ctx, "reference": "x=x"}
    report = check({**claim, "solutions": [bad, "1"]})
    assert report.outcome == O.CONTRADICTED and report.extraneous == (bad,) and report.missing
    assert check({**claim, "solutions": ["1"]}).outcome == O.INCOMPLETE_SOLUTION


def test_both_sides_of_boundary_data_are_restricted():
    ode = {"check": "ode", "candidate": "x", "forcing": "1", "coefficients": ["0", "1"]}
    bc = {"kind": "initial", "order": 0, "at": "0"}

    def verify(value):
        return check({**ode, "conditions": [{**bc, "value": value}]}).outcome

    assert verify("x") == O.VERIFIED
    assert verify("x+1") == O.CONTRADICTED
    assert verify("x/x-1") == O.DOMAIN_VIOLATION

    pde = {
        "check": "pde",
        "context": {"symbols": XY, "nonzero": ["x-y"]},
        "candidate": "x+y",
        "terms": [{"axes": ["x"], "coefficient": "1"}],
        "forcing": "1",
    }

    def boundary(x, y):
        return check(
            {
                **pde,
                "conditions": [
                    {"kind": "boundary", "axes": [], "at": {"x": x, "y": y}, "value": "x+y"}
                ],
            }
        ).outcome

    assert boundary("1", "2") == O.VERIFIED
    assert boundary("2", "2") == O.DOMAIN_VIOLATION


def test_arbitrary_offset_must_remain_independently_variable():
    # y(C) = -C fits the declaration and collapses the claimed family to one primitive.
    ctx = {"symbols": {**XY, "C": "1", "z": "1"}}
    claim = {"check": "general_integral", "reference": "x", "candidate": "x**2/2+C+y"}

    def result(**dependencies):
        return check({**claim, "context": {**ctx, "dependencies": dependencies}})

    assert result().outcome == O.VERIFIED
    assert result(y=["z"]).outcome == O.VERIFIED
    for report in (result(y=["C"]), result(y=["z"], z=["C"]), result(C=["y"])):
        assert report.outcome == O.ASSUMPTION_DEPENDENT
        assert report.obligations
    # Generality of the family and validity of a given primitive are separate claims.
    assert (
        check(
            {**claim, "check": "primitive", "context": {**ctx, "dependencies": {"y": ["C"]}}}
        ).outcome
        == O.VERIFIED
    )
