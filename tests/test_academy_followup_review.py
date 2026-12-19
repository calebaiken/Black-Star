"""Fast checks available without installing the training dependencies."""

import shutil
import subprocess
import sys

import pytest

from blackstar.academy_ii.followup.design import ROOT
from examples.review_academy_followup import certify, decision, integers, read, review


def test_standard_library_only_command():
    command = [sys.executable, "-S", "-m", "examples.review_academy_followup"]
    output = subprocess.check_output(command, text=True)
    assert "180 decoder records" in output
    assert "23109 correct, 20091 wrong, 0 unresolved" in output
    assert "Raw predictions skipped" in output


def test_certificate_distinguishes_unresolved_ties_from_failure():
    def verdict(intercept):
        return decision(*integers([0.0, 1.0, 0.0, intercept]), 310, 7, 3)

    assert verdict(-1) == "correct"
    assert verdict(-0.25) == "wrong"
    assert verdict(-0.5) == "unresolved"
    assert verdict(-0.5 - 2**-24) == "unresolved"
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
