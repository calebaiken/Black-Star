"""Exploratory diagnoses must preserve counterexamples and abstentions."""

from fractions import Fraction as Q

from blackstar.academy_ii.followup.numerics import Formula
from blackstar.academy_ii.followup.sensitivity import (
    counterexample,
    delete_terms,
    rounding,
    witness_value,
)


def test_integer_witness_can_only_falsify():
    assert counterexample("10*x**3", "10*x**4") == 2
    assert counterexample("3**2**3", "729") == 1
    assert witness_value("3**2**3", 2) == 6561
    assert counterexample("2*3*x**2", "6*x*x") is None
    for text in [
        "",
        "0**0",
        "2**2**9",
        "x**25",
        ".5",
        "x-x",
        "x()",
        "x#",
        "x***2",
        "y",
        "x**-1",
        "1/0",
        "x*" * 200,
    ]:
        assert witness_value(text, 1) is None
        assert counterexample(text, "4") is None


def test_nuisance_weights_can_cause_errors_or_cancel_bias():
    f = Formula((1, 1, 0, 0), (Q(1, 2), 1, Q(-1, 2), -1))
    counts = delete_terms(f, [(2, 8, 2, 1), (2, 8, 0, 1), (0, 8, 2, 1)])
    assert counts["unchanged"]["correct"] == 1
    for name in ("drop_a", "drop_b"):
        assert counts[name] == {"correct": 1, "lost": 1, "gained": 1, "changed_integer": 2}
    assert counts["drop_both"]["correct"] == 3
    assert counts["drop_both"]["gained"] == 2


def test_recorded_integer_changes_and_rendering_guard_are_separate():
    f = Formula((1, 1, 0, 0), (0, 1, 0, -1))
    t = [{"input": [3, 7, 0], "toy": [21.125, 6.5]}, {"input": [3, 8, 0], "toy": [1.1e9, 6.5]}]
    assert rounding(f, t, "toy") == {
        "triples": 2,
        "product_changed": 1,
        "decrement_changed": 1,
        "guard_changed": 1,
    }


def test_trace_counts_all_uses_and_rejects_unobserved_changes(tmp_path):
    import pytest

    from blackstar.academy_ii.evaluate import record
    from blackstar.academy_ii.followup.sensitivity import trace_precision
    from blackstar.academy_ii.predictions import Answer
    from blackstar.academy_ii.problems import row
    from blackstar.generalization.interfaces import Fields

    changes = {(320, 7, 3): ([2240.0, 5.5], (Q(2240), Q(549, 100)))}
    reader = "canonical"
    file = "reader_canonical-7.jsonl"
    items = [row("factorial", f"diff 320*{v}**7+3", f"2240*{v}**6") for v in ("x", "y")]
    answers = [Answer(None, fields=Fields(Q(320), Q(7), Q(3), v)) for v in ("x", "y")]
    hashes = {file: record(tmp_path / file, items, answers)}
    traced = trace_precision(changes, items, tmp_path, hashes, [reader], 7)[reader]
    assert traced["uses"] == traced["fp32_hits"] == traced["changed_success"] == 2
    assert traced["rational_hits"] == 0
    assert traced["fp32_decrement_tie"] == 2
    with pytest.raises(ValueError, match="unmatched"):
        trace_precision(
            {(321, 7, 3): changes[(320, 7, 3)]}, items, tmp_path, hashes, [reader], 7
        )
