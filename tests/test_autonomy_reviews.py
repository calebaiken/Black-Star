"""Counterexamples for the second implementation of reference and evidence checks."""

import copy
from fractions import Fraction as F

import pytest

from blackstar.autonomy.design import ARCHIVE, Study
from blackstar.geometry.records import publish, read
from examples import audit_autonomy_groups as groups
from examples import review_autonomy as review


def test_independent_rational_derivative_checks_the_hole_and_renaming():
    p, dy, numerator = groups.fingerprint("(3*x**3+2)/x")
    assert groups.values([(2, 3), (-1, 2)]) == p
    assert dy == groups.values([(-2, -2), (1, 6)])
    assert numerator == groups.fingerprint("2+z**3*3")[0]
    assert groups.values([("1/2", "2")]) is None
    assert groups.values([(F(25), "2")]) is None
    with pytest.raises(ValueError):
        groups.fingerprint("x**24*x")


def test_chain_exclusion_checks_through_regrouping():
    assert groups.motif(groups._parse("(x+2)**4*(x*8)"))
    assert groups.motif(groups._parse("((x+2)**4*5)*x"))
    assert not groups.motif(groups._parse("x**4*(x*8)"))
    assert not groups.motif(groups._parse("5*(x+2)**4+x**9"))


def test_independent_smoke_references(monkeypatch):
    monkeypatch.setattr(groups, "STAGES", ("smoke",))
    work = groups.PUBLIC
    stats = groups.fields(work, set(), set())
    assert stats["twins"] == 90
    assert groups.signals(work, set())["radii"] == 36
    assert groups.metrics(work)["groups"] == 40
    assert groups.proofs(work, set(), set(), set())["witness_steps"] == 59
    assert groups.fields(work, set(), set(), "response")["graph_groups"] == 32


def test_independent_leaf_exchange():
    a = groups._parse("(2+3)-x")
    b = groups._parse("(2+x)-3")
    values = groups.swapped(a, b)
    assert sorted(d for d, _, _ in values) == [1, 2]
    assert values[0][1:] == values[1][:0:-1]
    with pytest.raises(ValueError):
        groups.swapped(a, groups._parse("(2*x)-3"))


def test_reviewer_requires_distinct_unmodified_locks(tmp_path):
    study = Study("programs", ARCHIVE / "programs")
    source = study.archive / "pilot/lock"
    for filename in ("lock.json", "controls.json", "training.json.gz"):
        publish(tmp_path / filename, read(source / filename))
    plan = study.configuration()
    summary, fits, _ = review.ledger(tmp_path, study, plan, "pilot")
    assert summary["fits"] == 30
    mutated = copy.deepcopy(fits)
    mutated[-1]["labels"] += 1
    other = tmp_path / "copy"
    publish(other / "training.json.gz", mutated)
    for filename in ("lock.json", "controls.json"):
        publish(other / filename, read(source / filename))
    with pytest.raises(ValueError, match="all fits"):
        review.ledger(other, study, plan, "pilot")
