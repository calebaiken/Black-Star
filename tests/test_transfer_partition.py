from collections import Counter
from dataclasses import replace
from fractions import Fraction

import pytest

from blackstar.generalization.dataset import (
    TESTS,
    development,
    held_out,
    paired_views,
    product,
    render,
)
from blackstar.generalization.partition import (
    public_rows,
    signatures,
    tree_key,
    verify_partitions,
)


def test_frozen_development():
    assert public_rows() == development()
    train = [r for r in public_rows() if r.split == "train"]
    assert Counter(r.level for r in train) == {1: 108, 2: 108, 3: 108}
    assert len(signatures(train)["coefficient"]) == 64
    assert "6" not in signatures(train)["degree"]


def test_disjoint_design_with_synthetic_key():
    rows = held_out(111)
    assert Counter(r.split for r in rows) == dict.fromkeys(TESTS, 36)
    verify_partitions(development() + rows)
    views = paired_views(rows)
    assert len(views) == 180
    assert {r.derivative for r in views} == {
        r.derivative for r in rows if r.split == "combination"
    }
    with pytest.raises(ValueError, match="repeated canonical_target"):
        verify_partitions(rows[:-1] + [replace(rows[-1], derivative=rows[0].derivative)])


def test_polynomial_and_syntax_audit():
    assert tree_key("3*x+1", commutative=True) == tree_key("1+y*3", commutative=True)
    assert tree_key("3*x+1", abstract=True) == tree_key("7*y+100", abstract=True)
    assert tree_key("3*x+1") != tree_key("x*3+1")
    assert render(product({1: 1, 0: 1}, {1: 1, 0: -1})) == "1*x**2-1"
    assert render({Fraction(-1, 2): Fraction(1, 3)}) == "1/3*x**(-1/2)"


def test_released_holdout_and_result_integrity():
    import json
    from pathlib import Path

    from blackstar.generalization.partition import release
    from blackstar.generalization.report import aggregate
    from blackstar.training import fingerprint

    root = Path("results/v05")
    test = release(root / "final.seed")
    rows = public_rows() + test + paired_views(test)
    scores = json.loads((root / "scores.json").read_text())
    assert {r["dataset_sha256"] for r in scores} == {fingerprint(rows)}
    lock = json.loads((root / "training.json").read_text())
    assert aggregate(scores, lock) == json.loads((root / "comparisons.json").read_text())
