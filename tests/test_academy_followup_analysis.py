import numpy as np
import pytest

from blackstar.academy_ii.followup.analysis import (
    central_weights,
    decoder_scores,
    estimate,
    minus,
    parameter_weights,
    summarize,
)
from blackstar.academy_ii.predictions import Answer
from blackstar.academy_ii.problems import row
from examples.academy_followup_holdouts import generate


def test_parameter_bootstrap_crosses_pairs_and_roots():
    rows = [row(**item) for item in generate("A", "4" * 32) if item["split"] == "parameter"]
    p, draws = parameter_weights(rows, 100, np.random.default_rng(71391))
    for family in ("add", "linear", "power"):
        ids = [i for i, r in enumerate(rows) if r.family == family]
        assert p[ids].sum() == pytest.approx(1 / 3)
        assert np.allclose(draws[:, ids].sum(axis=1), 1 / 3)
        if family == "linear":
            block = sorted(ids, key=lambda i: (rows[i].problem.params[:2], int(rows[i].answer)))
            a = draws[:, block].reshape(100, 12, 8)
            assert np.allclose(a, 3 * a.sum(2, keepdims=True) * a.sum(1, keepdims=True))
        if family == "add":
            order = sorted(ids, key=lambda i: rows[i].answer)
            assert np.array_equal(draws[:, order[::2]], draws[:, order[1::2]])


def test_perfect_seed_anticorrelation_has_zero_group_interval():
    d = central_weights(200, np.random.default_rng(71391))
    assert d[1].shape == (200, 48)
    assert np.array_equal(d[1][:, ::3], d[1][:, 2::3])
    left = estimate([[1] * 48, [0] * 48], d, 2)
    right = estimate([[0] * 48, [1] * 48], d, 2)
    effect = summarize(minus(left, right))
    assert effect["values"] == pytest.approx([1, -1])
    assert effect["sd"] == pytest.approx(2**0.5)
    assert effect["group95"] == [0, 0]
    with pytest.raises(ValueError, match="unmatched"):
        estimate([[1] * 48], d, 5)


def test_macro_differs_from_prompt_and_unsupported_is_separate():
    rows = [
        row("parameter", "4+5", "9"),
        row("parameter", "3+6", "9"),
        row("parameter", "solve 2*x+1=15", "7"),
        row("parameter", "diff 110*x**4+3", "440*x**3"),
        row("scalar_shift", "55+62", "117"),
        row("factorial", "diff 210*x**7+3", "1470*x**6"),
    ]
    predictions = [
        Answer("4+5"),
        Answer("9"),
        Answer("abs(7)"),
        Answer(None, "unterminated"),
        Answer(None, "invalid"),
        Answer(None, "abstain"),
    ]
    scores, bits = decoder_scores(rows, predictions)
    assert bits == [1, 1, 0, 0]
    assert scores["parameter"]["family_macro"] == pytest.approx(1 / 3)
    assert scores["parameter"]["exact_macro"] == pytest.approx(1 / 6)
    assert scores["parameter"]["prompt_accuracy"] == 0.5
    assert scores["parameter"]["unsupported"] == scores["parameter"]["unterminated"] == 1
    assert scores["scalar_shift"]["invalid"] == scores["factorial"]["abstain"] == 1
