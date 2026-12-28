"""Cross-check complete integer solution sets without reusing the polynomial solver."""

import json
from pathlib import Path

import pytest

from blackstar.sentinel_v3 import Outcome as O
from blackstar.sentinel_v3 import check
from examples.audit_integer_sets import audit


@pytest.mark.parametrize(
    "reference,solutions,extra",
    [
        ("sqrt(2*x)=x-4", ["8"], "2"),
        ("x-4=sqrt(2*x)", ["8"], "2"),
        ("2*abs(x)=x+1", ["-1/3", "1"], "0"),
        ("sqrt(-x)=x", ["0"], "-1"),
        ("sqrt(2*x)/(x-2)=x/(x-2)", ["0"], "2"),
    ],
)
def test_squaring_products_restores_signs_and_denominators(reference, solutions, extra):
    claim = {"check": "solution_set", "reference": reference, "solutions": solutions}
    assert check(claim).outcome == O.VERIFIED
    report = check({**claim, "solutions": [*solutions, extra]})
    assert report.outcome == O.EXTRANEOUS_SOLUTION and report.extraneous == (extra,)


def test_full_finite_oracle_and_released_counts():
    root = Path("results/v04")
    original = json.loads((root / "integer_sets_first.json").read_text())
    result = audit(check)
    assert result["sha256"] == original["sha256"]
    assert original["totals"]["abstained"] == len(original["exceptions"]) == 141
    assert result["totals"]["match"] == 7458
    assert not result["exceptions"]
    recheck = json.loads((root / "integer_sets_recheck.json").read_text())
    for key in ("totals", "by_family", "by_domain", "sha256", "version", "exceptions"):
        assert result[key] == recheck[key]
