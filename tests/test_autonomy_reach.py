"""Locality witnesses and one intervention with no hidden operand truth."""

import random
from pathlib import Path

import pytest
import torch

from blackstar.autonomy import pointers, reach, reach_data, reach_score
from blackstar.autonomy.calculus import structural
from blackstar.autonomy.programs_data import Pool
from blackstar.geometry.records import read

PLAN = read(Path("configs/autonomy_reach.json"))


def _examples(seed):
    x, _ = reach_data.draw(Pool(set(), set(), set()), random.Random(seed), "distant")
    return [r["views"][0] for r in x], torch.tensor([r["annotations"][0]["program"] for r in x])


@pytest.mark.parametrize("family", ["pointer", "upward"])
def test_six_rounds_cannot_resolve_remote_dependence(family):
    torch.manual_seed(202)
    x, y = _examples(902)
    features = pointers.features(x)
    six = reach.build(PLAN, family + "6").double()
    ten = reach.build(PLAN, family + "10").double()
    ten.load_state_dict(six.state_dict())
    assert y[:, 0, 0].tolist() == [0, 1]
    a = six(*features)
    b = ten(*features)
    assert a[0, 0, 0].item() == a[1, 0, 0].item()
    assert (features[0][0] != features[0][1]).sum() == 2
    assert b.shape == a.shape
    # This is an architectural upper bound. Extra rounds need not imply correctness.
    for net, pred in [(six, a), (ten, b)]:
        loss = pointers.objective(pred, y)
        loss.backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        assert any(p.grad.abs().sum() > 0 for p in net.parameters())


@pytest.mark.parametrize("panel", ["shallow", "distant", "sum"])
def test_only_two_leaves_exchange(panel):
    a, b = reach_data.pair(random.Random(305), panel)
    assert a.key(abstract=True) != b.key(abstract=True)
    depths = reach_data.exchanged(a, b)
    assert sorted(a.render()) == sorted(b.render())
    assert len(depths) == 2
    if panel == "distant":
        assert depths == [7, 7]
    assert structural(a)[0][0] == 0 and structural(b)[0][0] == 1


def test_consistency_is_not_an_oracle():
    program = [[1, 2, 0, 1], [0, 3, 1, 1], [0, 4, 1, 0], [0, 0, 0, 0]]
    forced = reach_score.constrain(program)
    assert forced == [[0, 2, 0, 1], [1, 3, 1, 1], [0, 4, 1, 0], [0, 0, 0, 0]]
    assert program[0][0] == 1
    # Wrong child decisions will still produce the wrong site selection.
    assert reach_score.constrain([[1, 2, 0, 0]]) == [[0, 2, 0, 0]]


def test_invalid_horizon():
    with pytest.raises(ValueError):
        reach.Upward(True)
    with pytest.raises(ValueError):
        reach.Upward(15)
