from fractions import Fraction as Q

import pytest

from blackstar.generalization.dataset import held_out
from blackstar.generalization.grading import coefficients
from blackstar.generalization.interfaces import Query, symbolic, verdict


@pytest.mark.parametrize(
    "source",
    [
        "x/x",
        "x**0",
        "a",
        "sin(x)",
        "1/0",
        "x**900",
        "x**(1/2)",
        "1.0",
        "x**(1/0)",
        "2#oops",
        "x.a",
        "__import__('os')",
        None,
        "",
        "0*(1/x)",
    ],
)
def test_outside_grading_domain(source):
    assert coefficients(source, "x", "real") is None


def test_exact_laurent_answer_and_removable_singularity():
    assert coefficients("x/x", "x", "nonzero") == ((0, 1),)
    assert coefficients("2*x**(1/2)/3", "x", "positive") == ((Q(1, 2), Q(2, 3)),)
    assert coefficients("(x+1)*(x-1)", "x", "real") == ((2, 1), (0, -1))
    assert coefficients("x-x", "x", "real") == ()


def test_independent_oracle_on_synthetic_key():
    rows = held_out(119)
    for name in {r.split for r in rows}:
        row = next(r for r in rows if r.split == name)
        query = Query(row.prompt, row.domain)
        expected = coefficients(row.answer, row.variable, row.domain)
        assert expected
        assert coefficients(symbolic(query), row.variable, row.domain) == expected
        assert verdict(query, row.answer) == "VERIFIED"


def test_partial_counters_and_paired_views():
    from blackstar.generalization.dataset import paired_views
    from blackstar.generalization.inference import Prediction
    from blackstar.generalization.interfaces import exact_parse
    from blackstar.generalization.metrics import rate, summarize
    from blackstar.generalization.report import compare

    row = next(r for r in held_out(3) if r.split == "combination")
    variant = paired_views([row])[0]
    right = Prediction(row.answer, exact_parse(Query(row.prompt, row.domain)))
    wrong = Prediction(None, route="abstain")
    record = summarize([row, variant], [right, wrong])
    assert record["scores"]["test"]["n"] == 1
    assert record["scores"]["test"]["joint"] == 1
    assert rate(record["scores"][variant.split], "selective_accuracy") is None
    assert record["paired"][variant.split]["lost"] == 1
    assert compare([3, 1, 4], [1, 2, 2])["paired_difference"]["mean"] == 1


def test_learned_role_readout_cannot_fall_back_to_exact_fields():
    from blackstar.generalization.arithmetic import METHODS, ProductControl, arithmetic
    from blackstar.generalization.inference import Prediction, modular
    from blackstar.generalization.interfaces import Fields
    from blackstar.generalization.partition import public_rows

    rows = [r for r in public_rows() if r.split == "train"]
    q = Query(rows[0].prompt, "real")
    predictions = modular(
        [q],
        [Prediction("0", Fields())],
        {m: arithmetic(m) for m in METHODS},
        ProductControl(rows),
    )
    for name in ("G_nmu", "E_exact_arithmetic", "J_hybrid"):
        assert predictions[name][0].text is None
    assert predictions["I_symbolic"][0].text == rows[0].answer


def test_trace_terminators_and_consistency():
    from blackstar.generalization.dataset import monomial
    from blackstar.generalization.inference import split_trace
    from blackstar.generalization.metrics import trace_metrics
    from blackstar.nano import T

    tail = T.encode("x") + [T.EOS] + T.encode("3,2,4,6,1")
    assert split_trace(tail) == ("x", None)
    assert split_trace(tail + [T.EOS]) == ("x", "3,2,4,6,1")
    row = monomial("validation", 3, 2, 4)
    assert trace_metrics(row, "intermediate", "3,2,4,6,1")["trace_complete"] == 1
    assert trace_metrics(row, "derivation", "3*2=6;2-1=1")["trace_complete"] == 1
    wrong = trace_metrics(row, "derivation", "4*2=8;2-1=1")
    assert wrong["trace_consistent"] and not wrong["trace_operands"]


def test_absent_head_is_unmeasured_and_does_not_erase_failed_parses():
    from blackstar.generalization.metrics import rate

    counts = {"n": 4, "monomials": 4}
    assert rate(counts, "rounded_product") is None
    assert rate(counts | {"raw": 1, "rounded_product": 1}, "rounded_product") == 0.25
