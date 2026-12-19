"""Use only throwaway keys. The registered panel contents are external to Git and CI."""

import copy
import gzip
import json
import math
from dataclasses import replace

import pytest

from blackstar.academy_ii.data import development
from blackstar.academy_ii.followup.design import ROOT, banks, create, grid, rates, settings
from blackstar.academy_ii.followup.factorial import index
from blackstar.academy_ii.followup.numerics import numeric_groups
from blackstar.academy_ii.followup.panels import check, disjoint, load_panel
from blackstar.academy_ii.problems import row
from examples.academy_followup_holdouts import create as author


def test_registered_exposure_and_rate_integral(tmp_path):
    cfg = settings()
    design, payload = create()
    assert len(set(grid(cfg))) == design["fits"] == 210
    assert design == json.loads((ROOT / "design.json").read_bytes())
    assert banks() == json.loads(json.dumps(payload))
    profiles = cfg["followup"]["profiles"]
    rate = rates(300, profiles["flat"])
    assert len(set(rate)) == 1
    assert math.fsum(rate) == pytest.approx(math.fsum(rates(300, profiles["cosine"])))
    assert rates(300, profiles["start"]) == [0.001] * 300
    (tmp_path / "design.json").write_bytes((ROOT / "design.json").read_bytes())
    changed = banks()
    changed["banks"]["7"][0][0] = 480
    (tmp_path / "exposure.json.gz").write_bytes(gzip.compress(json.dumps(changed).encode()))
    with pytest.raises(ValueError, match="batch commitment"):
        banks(tmp_path)


def test_external_commitment_checks_before_parsing(tmp_path):
    directory = tmp_path / "A"
    commitment = author(directory, "A", "1" * 32)
    (directory / "panel.jsonl").write_bytes(b"{")
    with pytest.raises(ValueError, match="changed"):
        load_panel(directory, "A", commitment)
    with pytest.raises(ValueError, match="wrong panel"):
        load_panel(directory, "B", commitment)
    with pytest.raises(ValueError, match="checkout"):
        author(ROOT / "forbidden", "A")
    with pytest.raises(FileExistsError):
        author(directory, "A", "1" * 32)


def test_disjoint_dummy_panels_and_independent_labels(tmp_path):
    panels = []
    for panel, key in (("A", "0" * 32), ("B", "1" * 32)):
        root = tmp_path / panel
        manifest = author(root, panel, key)
        assert manifest == author(tmp_path / (panel + "-again"), panel, key)
        cases, stats = load_panel(root, panel, manifest)
        assert len(cases) == 7143
        assert stats["parameter"]["groups"] == 167
        assert stats["parameter"]["targets"] == 56
        assert stats["scalar_shift"]["targets"] == 32
        assert stats["factorial"]["targets"] == stats["factorial"]["groups"] == 288
        assert stats["capacity"]["max_prefix"] + 23 <= 48
        assert sum(c.base for c in cases) == 288
        powers = [c for c in cases if c.item.family == "power"]
        groups = numeric_groups(powers)
        cells, pairs, blocks = index(powers)
        assert len(groups["all"]) == 864 and len(blocks) == 288
        assert groups["central_base"] == cells["central_base"]
        assert len(cells["central_base"]) == 48
        assert len(pairs["width"]) == len(pairs["rename"]) == 3456
        assert len(pairs["exchange"]) == 768
        for i, j in pairs["exchange"]:
            a, n, b = powers[i].item.problem.params
            assert powers[j].item.problem.params == (a, b, n)
        for name in ("rename", "swap", "wide", "commute", "combine", "brackets"):
            assert all(powers[i].item.group == powers[j].item.group for i, j in pairs[name])
        panels.append(cases)
        sample = next(c.item for c in cases if c.base)
        with pytest.raises(ValueError, match="label"):
            check([replace(sample, answer="1")], panel)
        with pytest.raises(ValueError, match="repeated"):
            check([sample, copy.copy(sample)], panel)
        with pytest.raises(ValueError, match="factorial support"):
            check([sample], "B" if panel == "A" else "A")
        with pytest.raises(ValueError, match="incomplete"):
            check([sample], panel)
    assert disjoint(*panels)["shared_scalar_targets"] == 63
    with pytest.raises(ValueError, match="share"):
        disjoint(panels[0], panels[0])


def test_old_problem_and_constant_shift_leakage():
    known = next(r for r in development() if r.family == "power")
    a, n, _ = known.problem.params
    shifted = row("factorial", f"diff {a}*y**{n}+314", known.answer.replace("x", "y"))
    assert shifted.group == known.group and shifted.id != known.id
    with pytest.raises(ValueError, match="reused"):
        check([shifted], "A")
    add = next(r for r in development() if r.family == "add")
    a, b = add.problem.params
    with pytest.raises(ValueError, match="reused"):
        check([row("parameter", f"{b}+{a}", add.answer)], "B")
