from types import SimpleNamespace

import pytest

from scripts.math_coverage import _Pred, component_scores


def row(answer="2*x"):
    return SimpleNamespace(
        prompt="diff x**2", variable="x", domain="real", answer=answer, family="power"
    )


@pytest.mark.parametrize(
    "text, status, coeff, power",
    [
        ("2*x", "exact", 1, 1),
        ("x+x", "exact", 1, 1),
        ("1", "wrong", 0, 0),
        ("3*x", "wrong", 0, 1),
        ("2*x**2", "wrong", 1, 0),
        ("-2*x", "wrong", 0, 1),
        ("2*x+1", "wrong", 1, 1),
        ("0", "wrong", 0, 0),
        ("1/0", "ungradeable", 0, 0),
        ("x+", "ungradeable", 0, 0),
        (None, "missing", 0, 0),
    ],
)
def test_coverage(text, status, coeff, power):
    s = component_scores([_Pred(text)], [row()])
    assert s["exact"] == int(status == "exact")
    assert (s["product"], s["decrement"]) == (coeff, power)
    assert s["literal_exact"] == int(text == "2*x")
    assert s["parse"] == int(status in ("wrong", "exact"))
    assert s[status] == 1
    assert sum(s[k] for k in ("wrong", "exact", "missing", "ungradeable")) == s["n"] == 1
    assert s["cat_exact"].get("power", 0) == s["exact"]


def test_absent_leading_term():
    s = component_scores([_Pred("x-x"), _Pred("1")], [row("0"), row("0")])
    assert s["exact"] == s["wrong"] == 1
    assert s["leading_n"] == s["product"] == s["decrement"] == 0


@pytest.mark.parametrize("lengths", [(0, 1), (1, 0)])
def test_incomplete_batch(lengths):
    with pytest.raises(ValueError):
        component_scores([_Pred("1")] * lengths[0], [row()] * lengths[1])


def test_broken_reference():
    with pytest.raises(ValueError):
        component_scores([_Pred(None)], [row("bad")])


def test_independent_structural_rows():
    from blackstar.generalization.dataset import held_out
    from blackstar.generalization.interfaces import (
        Query,
        differentiate_exact,
        differentiate_terms_exact,
    )

    for family in (
        "negative_power",
        "fractional_power",
        "composition",
        "nested",
        "tree",
        "product",
    ):
        case = next(r for r in held_out(17) if family in (r.split, r.family))
        q = Query(case.prompt, case.domain)
        for solve in (differentiate_exact, differentiate_terms_exact):
            assert component_scores([_Pred(solve(q))], [case])["exact"] == 1
