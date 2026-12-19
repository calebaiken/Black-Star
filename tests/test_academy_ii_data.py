"""Deliberately corrupt valid rows, including attacks that also update the metadata."""

import hashlib
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from blackstar.academy_ii.audit import ROOT, audit, blind_rows, inventory, public_manifest
from blackstar.academy_ii.data import development, trace
from blackstar.academy_ii.holdout import held_out
from blackstar.academy_ii.problems import canonical, capacity, inspect, row, validate
from blackstar.generalization.grading import coefficients
from blackstar.nano import T, prompt_ids
from examples.academy_ii_blind import create


@pytest.fixture(scope="module")
def public():
    return development() + held_out()


def first(rows, split, family):
    return next(r for r in rows if r.split == split and r.family == family)


def test_catalogue_and_frozen_hashes(public):
    state = random.getstate()
    assert public == development() + held_out()
    assert random.getstate() == state
    assert development(42) != development()
    assert public_manifest() == json.loads((ROOT / "dataset.json").read_text())
    sizes = inventory(public)["splits"]
    assert sizes["train"]["groups"] == 400
    assert sizes["parameter"]["prompts_with_seen_target"] == 160
    assert sizes["parameter"]["families"]["power"]["targets_seen_in_training"] == 0
    assert sizes["target"]["targets_seen_in_training"] == 0
    assert sizes["target"]["canonical_targets"] == 54
    power = [r for r in public if r.family == "power" and r.split == "train"]
    assert set(Counter(r.group for r in power).values()) == {2}
    assert {r.problem.params[1] for r in power} == set(range(2, 7))
    assert {r.problem.params[1] for r in public if r.split == "degree"} == {7, 8, 9}


def test_independent_label_and_token_checks(public):
    assert capacity(public)["max_answer_with_eos"] == 13
    for r in public:
        validate(r)
        expected = tuple(
            (int(n), str(c)) for n, c in coefficients(r.answer, r.problem.variable, "real")
        )
        assert expected == r.problem.target
        if r.split == "train":
            assert (
                len(prompt_ids(r.prompt))
                + len(T.encode(r.answer))
                + 1
                + len(T.encode(trace(r)))
                <= 64
            )
    for kw in [{"limit": 12}, {"context": 45}]:
        with pytest.raises(ValueError):
            capacity(public, **kw)
    with pytest.raises(ValueError):
        trace(first(public, "parameter", "add"))
    with pytest.raises(ValueError):
        row("train", "diff 4*x**2+5", "8*x**2")


def test_canonicalization_with_relabelling_and_commutation():
    assert canonical("(x+1)*(x+1)") == canonical("2*y+1+y**2", "y")
    assert inspect("2+1").group == inspect("(1)+(2)").group
    assert inspect("solve 2*x+3=5").group == inspect("solve 5=3+y*2").group
    assert inspect("diff 4*x**3+2").group == inspect("diff 9+y**2*y*4").group
    assert inspect("diff 4*x**3+2").group != inspect("diff 3*x**4+2").group
    for text in ["f(x)", "__import__('os')", "z+1", "x/x"]:
        with pytest.raises(ValueError):
            canonical(text)


@pytest.mark.parametrize(
    "corruption",
    [
        {"group": "forged"},
        {"answer": "2+two"},
        {"split": "made_up"},
        {"difficulty": 99},
        {"family": "linear"},
        {"anchor": "bogus"},
    ],
)
def test_forged_metadata(public, corruption):
    with pytest.raises(ValueError):
        audit([replace(public[0], **corruption), *public[1:]])


def test_fail_closed_on_semantic_overlaps(public):
    a = first(public, "train", "add")
    p = first(public, "train", "power")
    u, n, _ = p.problem.params
    corruptions = [
        (
            row("target", "+".join(reversed(a.prompt.split("+"))), a.answer),
            "duplicate mathematical",
        ),
        (row("target", f"diff {u}*y**{n}+917", p.answer.replace("x", "y")), "group leaked"),
        (row("target", f"diff x**{n}*{u}+0", p.answer), "duplicate mathematical"),
        (row("degree", "diff 210*x**4+3", "840*x**3"), "unseen-degree"),
        (row("train", "diff 210*x**7+3", "1470*x**6"), "reserved degree"),
        (row("target", "solve 7*x+200=690", "70"), "canonical target"),
        (row("target", "0+70", "70"), "canonical target"),
        (row("target", "diff 111*x**3+9999", "333*x**2"), "leaked|reserved target"),
        (row("parameter", "solve 1*x+3=999", "996"), "parameter|familiar scalar"),
    ]
    for candidate, reason in corruptions:
        with pytest.raises(ValueError, match=reason):
            audit([*public, candidate])
    with pytest.raises(ValueError, match="duplicate prompt"):
        audit(public + [a])
    with pytest.raises(ValueError, match="stratum"):
        audit(public[:-1])
    with pytest.raises(ValueError, match="anchor"):
        audit([replace(r, anchor=p.id) if r.split == "syntax" else r for r in public])


def test_blind_independent_commitment(public, tmp_path):
    for n in range(3):
        root = tmp_path / str(n)
        info = create(root, f"{n:032x}")
        assert info == create(tmp_path / f"again-{n}", f"{n:032x}")
        blind = blind_rows(root, info)
        audit(public + blind, final=True)
        stats = inventory(public + blind)["splits"]["blind"]
        assert stats["prompts"] == 108 and stats["canonical_targets"] == 57
        assert stats["targets_seen_in_training"] == 0
        with pytest.raises(FileExistsError):
            create(root)
        with (root / "blind.jsonl").open("ab") as f:
            f.write(b"\n")
        with pytest.raises(ValueError, match="blind sample"):
            blind_rows(root, info)
    with pytest.raises(ValueError, match="outside"):
        create(Path("runs/blocked-blind"))


def test_no_historical_measurement_changed():
    checks = json.loads((ROOT / "history.json").read_text())["sha256"]
    assert len(checks) == 10
    for name, value in checks.items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == value
