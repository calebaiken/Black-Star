import copy
from fractions import Fraction

import pytest

from blackstar.autonomy.calculus import (
    Invalid,
    Obligation,
    Unsupported,
    execute,
    has_motif,
    propose,
    request,
    structural,
)
from blackstar.generalization.grading import coefficients
from blackstar.generalization.interfaces import Query, verdict


@pytest.mark.parametrize(
    ("text", "exact", "domain", "novel"),
    [
        (
            "x**3*(x+2)**4+5*(x-1)**2",
            "7*x**6+48*x**5+120*x**4+128*x**3+48*x**2+10*x-10",
            "real",
            True,
        ),
        (
            "(2+z)**4*z**3+(z-1)**2*5",
            "7*z**6+48*z**5+120*z**4+128*z**3+48*z**2+10*z-10",
            "real",
            True,
        ),
        ("((3/4)*t-1)**2", "9/8*t-3/2", "real", False),
        ("(t**2/ t)", "1", "nonzero", False),
        ("(x+2)**3/x", "2*x+6-8*x**-2", "nonzero", False),
        ("1-x*(x*x)+(2*3)**2", "-3*x**2", "real", False),
        ("x-x", "0", "real", False),
        ("x", "1", "real", False),
    ],
)
def test_known_plans_and_independent_verification(text, exact, domain, novel):
    query = request(text, domain)
    assert has_motif(query.expression) is novel
    plan = structural(query.expression)
    answer = propose(text, domain, plan)["answer"]
    assert answer == exact
    assert verdict(Query("diff " + text, domain), answer) == "VERIFIED"
    assert dict(coefficients(exact, query.variable, domain)) == execute(query, plan)


def test_selection_error_and_masked_error_are_distinct():
    for base, expected in [("x+3", "VERIFIED"), ("4*x+3", "CONTRADICTED")]:
        text = f"({base})**2"
        program = structural(request(text).expression)
        assert program[0][0] == 1
        program[0][0] = 0
        answer = propose(text, "real", program)["answer"]
        assert verdict(Query("diff " + text, "real"), answer) == expected


@pytest.mark.parametrize(
    "bad", [None, [], [[0, 4, 1, 1]], [[True, 4, 1, 0]], [[0, 9, 1, 0]], [[0, 2, 1, 0]]]
)
def test_no_implicit_exact_fallback(bad):
    response = propose("x**2", "real", bad)
    assert response["status"] == "abstain" and response["answer"] is None


def test_effect_of_wrong_bindings():
    query = request("((1/3)*v)**3")
    steps = structural(query.expression)
    assert execute(query, steps) == {2: Fraction(1, 9)}
    corrupted = copy.deepcopy(steps)
    corrupted[1][2:] = [1, 0]
    assert execute(query, corrupted) == {}
    with pytest.raises(Invalid):
        execute(query, steps + steps)


def test_domain_is_not_erased_and_unsupported_input_is_not_false():
    with pytest.raises(Obligation):
        request("x**2/x")
    assert propose("x/x", "real", [])["requires"] == "require x != 0"
    assert propose("x+", "real", [])["status"] == "malformed"
    for text in (
        "x/y",
        "x**x",
        "2/x",
        "x**25",
        "cos(x)",
        "x+y",
        "()" * 129,
        'x+__import__("os")',
        "x/(x+1)",
        "x**2 # fake",
        "x*x*x\n",
    ):
        with pytest.raises((Invalid, Unsupported)):
            request(text, "nonzero")
    assert propose("x**25", "real", [])["status"] == "unsupported"
