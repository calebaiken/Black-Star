"""Check the post-study expectation with exhaustive finite permutations."""

from fractions import Fraction
from itertools import permutations
from statistics import mean

import pytest

from examples.audit_academy_answers import answer, counts, parameter_rates, target


@pytest.mark.parametrize(
    "outputs",
    [
        ["A", "B", "A", "C"],
        ["C", "A", "B", "A"],
        ["A", "B", None, "outside"],
        [None, None, None, None],
        ["A"] * 4,
    ],
)
def test_expected_matches_include_repeat_labels_and_failures(outputs):
    labels = ["A", "B", "A", "C"]
    n, eligible, hits, pairs = counts(labels, outputs)
    assert eligible == sum(y in labels for y in outputs)
    assert hits <= eligible
    expected = mean(
        sum(y == labels[i] for i, y in enumerate(assignment))
        for assignment in permutations(outputs)
    )
    assert expected == pairs / n
    assert counts(labels, outputs[::-1])[-1] == pairs
    with pytest.raises(ValueError, match="matched"):
        counts(labels, outputs[:-1])


def test_expectation_weights_families_equally():
    rows = [
        ("A", "fit", "parameter", "add", 2, 2, 2, 2),
        ("A", "fit", "parameter", "linear", 10, 0, 0, 0),
        ("A", "fit", "parameter", "power", 3, 1, 0, 1),
        ("A", "fit", "factorial", "power", 20, 20, 20, 20),
    ]
    assert list(parameter_rates(rows)) == [
        ("A", "fit", Fraction(1, 3), Fraction(11, 54), Fraction(7, 54))
    ]
    with pytest.raises(ValueError, match="family"):
        list(parameter_rates(rows[1:]))
    with pytest.raises(ValueError, match="duplicate"):
        list(parameter_rates(rows + rows[:1]))


def test_integer_labels_and_literal_only_graded_outputs():
    assert target("10+7") == ("add", "17")
    assert target("solve 2*x+3=19") == ("linear", "8")
    assert target("diff 333*x**10+3") == ("power", "3330*x**9")
    assert answer({"id": "abc", "failure": "unterminated"}) is None
    assert answer({"id": "abc", "text": "2+2"}) == "2+2"
    for text in ("solve 2*x+3=18", "solve 0*x+3=3", "diff x**5", "f()"):
        with pytest.raises(ValueError):
            target(text)
    with pytest.raises(ValueError):
        answer({"id": "abc", "failure": "abstain", "text": "17"})
