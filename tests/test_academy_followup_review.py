"""Fast checks available without installing the training dependencies."""

import shutil
import subprocess
import sys

import pytest

from blackstar.academy_ii.followup.design import ROOT
from examples.audit_academy_arithmetic import certify, decision, integers, transitions
from examples.review_academy_followup import read, review


def test_standard_library_only_command():
    command = [sys.executable, "-S", "-m", "examples.review_academy_followup"]
    output = subprocess.check_output(command, text=True)
    assert "180 decoder records" in output
    assert "23109 correct, 20091 wrong, 0 unresolved" in output
    assert "Raw predictions skipped" in output


def test_certificate_distinguishes_unresolved_ties_from_failure():
    def verdict(intercept):
        return decision(*integers([0.0, 1.0, 0.0, intercept]), 310, 7, 3)

    assert verdict(-1) == ("correct", 6)
    assert verdict(-0.25) == ("wrong", 7)
    assert verdict(0.5) == ("wrong", None)
    assert verdict(-0.5) == ("unresolved", None)
    assert verdict(-0.5 - 2**-24) == ("unresolved", None)
    for v in (1.01, 0.1, float("nan"), float("inf"), 2**-65):
        with pytest.raises(ValueError):
            verdict(v)


def test_changed_arithmetic_and_tables_fail_closed(tmp_path):
    key = "units_original-7"
    fit = read(ROOT / "training.json.gz")[key]
    bounds = read(ROOT / "diagnostics.json.gz")["integer_boxes"][key]
    fake = {**fit["weights"], "multiply": [1, 1, 1, 0]}
    with pytest.raises(ValueError, match="multiplication"):
        certify(fake, bounds)
    bounds["cells"]["3/4/base"]["wrong"] += 1
    with pytest.raises(ValueError, match="certificate"):
        certify(fit["weights"], bounds)
    folder = tmp_path / "records"
    shutil.copytree(ROOT, folder)
    with (folder / "tables/readers.csv").open("ab") as f:
        f.write(b"fake result")
    with pytest.raises(ValueError, match="CSV"):
        review(folder)


def test_invariance_counts_changes_even_between_two_wrong_integers():
    pairs = [(1, 1, 1), (2, 2, 1), (3, 4, 1), (1, 3, 1), (3, 1, 1), (None, 1, 1)]
    assert transitions(pairs) == {
        "pairs": 6,
        "changed": 3,
        "gained": 1,
        "lost": 1,
        "different_wrong": 1,
        "both_correct": 1,
        "same_wrong": 1,
        "unresolved": 1,
    }
    audit = read(ROOT / "arithmetic_audit.json")
    assert audit["unresolved_integers"] == 0
    assert audit["stage"] == "post hoc"
    assert len(audit["units"]) == 10
    for group in audit["contrasts"].values():
        for kind, c in group.items():
            assert c["changed"] == c["lost"] + c["gained"] + c["different_wrong"]
            assert c["pairs"] == (10800 if kind == "coefficient" else 7200)
            assert (
                c["pairs"]
                == c["changed"] + c["both_correct"] + c["same_wrong"] + c["unresolved"]
            )


def test_integer_certificate_matches_exact_fractions():
    from fractions import Fraction

    stored = read(ROOT / "training.json.gz")
    for key, unit in stored.items():
        if not key.startswith("units_"):
            continue
        weights = [v for (v,) in unit["weights"]["add"]]
        scaled = integers(weights)
        exact = list(map(Fraction, weights))
        for a in (210, 289, 2010, 2089):
            for n in range(4, 13):
                for b in (3, 314):
                    y = sum(c * x for c, x in zip(exact, [a, n, b, 1], strict=True))
                    outcome, answer = decision(*scaled, a, n, b)
                    assert answer == round(y)
                    assert outcome == ("correct" if answer == n - 1 else "wrong")
