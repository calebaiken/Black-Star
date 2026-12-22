from collections import Counter
from fractions import Fraction
from itertools import product

import pytest

from blackstar.composition.algebra_data import (
    audit_math,
    audit_signed,
    banks,
    layout,
    math_groups,
    signed_grids,
)
from blackstar.composition.design import STAGES, Study
from blackstar.generalization.interfaces import VARIABLE, A, B, N
from blackstar.geometry.records import read
from blackstar.nano import T, prompt_ids

STUDY = Study("algebra")


def test_frozen_algebra_records(tmp_path):
    audit = read(STUDY.design / "index.json")
    assert STUDY.freeze(tmp_path / "rebuild") == audit
    evidence = audit["audit"]
    assert evidence["target_groups"] == 1712
    assert evidence["canonical_polynomials"] == 3424
    assert evidence["history"]["prior_keys"] == 6263
    assert evidence["history"]["canonical_overlap"] == 0
    assert evidence["novel_ac_trees"]["compose"] == 1
    train, valid, test = (
        set(evidence["ordered_anonymized_layouts"][k]) for k in ("train", "validation", "test")
    )
    assert not (train & valid or test & (train | valid))
    assert layout("diff a**12*(345)+(6)") == layout("diff x**3*(54)+(6789)")


def test_counterfactuals_and_numeric_signs():
    seen = set()
    for stage in STAGES:
        for name, rows in STUDY.data(stage, "test")["algebra"].items():
            for case in rows:
                assert case["group"] not in seen
                seen.add(case["group"])
                base, renamed, reordered = case["views"]
                assert base["name"] == reordered["name"]
                assert base["name"] != renamed["name"]
                assert (
                    base["prompt"][5:].replace(base["name"], renamed["name"])
                    == renamed["prompt"][5:]
                )
                assert layout(base["prompt"]) != layout(reordered["prompt"])
                assert (int(case["b"]) < 0 and Fraction(case["a"]) < 0) == (name == "negative")
                assert (case["n"] >= 7) == (name == "degree")
                for view in case["views"]:
                    labels = list(zip(prompt_ids(view["prompt"]), view["tags"], strict=True))

                    def read_tag(tag, labels=labels):
                        return T.decode([x for x, v in labels[1:-1] if v == tag])

                    assert read_tag(A) == case["a"]
                    assert read_tag(B) == str(case["b"])
                    assert read_tag(N) == str(case["n"])
                    assert set(read_tag(VARIABLE)) == {view["name"]}


def test_reject_modified_and_crossed_data():
    cfg = STUDY.configuration()
    bad = math_groups(cfg)["smoke"]
    bad["layout"][0] = bad["train"][0]
    with pytest.raises(ValueError, match="duplicated"):
        audit_math({"smoke": bad}, cfg)
    signed = signed_grids(cfg)
    del signed["confirm"]["scale"][0]
    with pytest.raises(ValueError, match="signed operand"):
        audit_signed(signed)


@pytest.mark.parametrize("stage", STAGES)
def test_common_practice_and_banks(stage):
    cfg = STUDY.configuration()
    fixed = STUDY.data(stage, "banks")
    settings = cfg["stages"][stage]
    per = settings["per_family"]
    for seed in settings["seeds"]:
        table = banks(cfg, stage, seed)
        assert table == fixed[str(seed)]
        k = 3 if stage == "smoke" else 60
        groups = table["shuffle"]
        for order in cfg["orders"]:
            rows = table[order]
            assert all(len(set(batch)) == 16 for batch in rows)
            assert sorted(rows) == sorted(groups)
            assert rows[-k:] == groups[-k:]
            assert [r[0] // per for r in rows[-k:]] == [0, 1, 2] * (k // 3)
            assert all(len({i // per for i in batch}) == 1 for batch in rows)
            freq = Counter(i for batch in rows for i in batch)
            assert set(freq) == set(range(3 * per))
            assert set(freq.values()) == {2 if stage == "smoke" else 10}
        if stage != "smoke":
            freq = Counter(i for batch in table["arithmetic"] for i in batch)
            assert len(freq) == 640 and set(freq.values()) == {15}


def test_grid_crossing():
    x = [r["x"] for r in STUDY.data("confirm", "development")["units"]["train"]]
    levels = [{r[j] for r in x} for j in range(3)]
    assert list(map(len, levels)) == [20, 8, 4]
    assert set(product(*levels)) == {tuple(r[:3]) for r in x}
