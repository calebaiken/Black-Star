import copy

import pytest
import torch

from blackstar.composition.derivations import moves
from blackstar.composition.design import Study
from blackstar.composition.expressions import parse
from blackstar.composition.proof_score import inspect_trace
from blackstar.composition.proof_tasks import RankNet, features
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep
from blackstar.geometry.records import read

STUDY = Study("proof")


def test_inputs_exclude_values_names_targets_and_policy_scores():
    a, b = parse("(x+6)*(2+8)"), parse("(w+78)*(111+98)")
    x, y = features(a, moves(a)), features(b, moves(b))
    torch.testing.assert_close(x, y)
    policy = RankNet()
    scores = policy(x)
    scores.sum().backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in policy.parameters())
    assert policy.rank(b, moves(b)) == scores.detach().tolist()


def test_proof_design_groups_and_typed_holdouts():
    seen = set()
    groups = []
    for stage in ("smoke", "pilot", "confirm"):
        development = STUDY.data(stage, "development")
        test = STUDY.data(stage, "test")
        train = set()
        for part in development.values():
            for item in part:
                assert item["verification"]["outcome"] == "VERIFIED"
                train.add(parse(item["source"]).key(abstract=True))
                assert item["id"] not in seen
                seen.add(item["id"])
        shapes = set()
        for item in test:
            assert item["id"] not in seen
            seen.add(item["id"])
            assert "teacher" not in item and "label" not in item
            shapes.add(parse(item["source"]).key(abstract=True))
        assert len(shapes) == 5 and shapes.isdisjoint(train) and shapes.isdisjoint(groups)
        groups.extend(shapes)
    assert len(seen) == 845


def test_policy_train_stop_restore_and_independent_goal_check(tmp_path):
    run = Run(STUDY, "smoke")
    work, ledger, raw, out = (tmp_path / name for name in ("work", "ledger", "raw", "out"))
    sweep(run, work, interrupt=True)
    locked = seal(run, work, ledger)
    assert locked["fits"] == 1 and locked["updates"] == 4
    assert read(ledger / "training.json.gz")[0]["resumed"]
    score(Locked(run, work, ledger), raw)
    data = analyze(run, raw, ledger, out)
    assert data["searches"] == 20 and data["sentinel_calls"] > 0
    assert data["sentinel_calls"] <= data["searches"] * data["limits"]["calls"]
    assert set(data["primary"]) == {"D1", "D2", "D3"}
    traces = read(out / "traces.json.gz")
    index, trace = next(
        (i, t) for i, t in enumerate(traces["compact"]) if t["outcome"] == "VERIFIED"
    )
    row = STUDY.data("smoke", "test")[index]
    forged = copy.deepcopy(trace)
    forged["attempts"][trace["path"][0]]["rule"] = "bad"
    with pytest.raises(ValueError, match="illegal"):
        inspect_trace(forged, row, "compact", data["limits"])
    forged = copy.deepcopy(trace)
    forged["attempts"][trace["path"][-1]]["report"]["outcome"] = "INCONCLUSIVE"
    with pytest.raises(ValueError, match="failure"):
        inspect_trace(forged, row, "compact", data["limits"])
    with pytest.raises(ValueError, match="invalid solved"):
        inspect_trace(trace, {**row, "reference": []}, "compact", data["limits"])
