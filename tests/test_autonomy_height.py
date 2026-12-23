"""The projection to greater depth changes scheduling. It supplies no answers."""

import json
import random

import pytest
import torch

from blackstar.autonomy import height_data as data
from blackstar.autonomy import height_score as score
from blackstar.autonomy.programs_data import Pool
from blackstar.autonomy.reach import Upward
from blackstar.composition.expressions import Op
from blackstar.geometry.records import read, require_hash


@pytest.mark.parametrize("h,op", [(11, Op.ADD), (12, Op.MUL), (13, Op.SUB)])
@pytest.mark.parametrize("domain", ["real", "nonzero"])
def test_fresh_height_positive_and_blind_spot(h, op, domain):
    pool = Pool(set(), set(), set())
    examples = data.draw(pool, random.Random(310 + h), h, op, domain)
    assert not pool.accept(examples, distinct=2)
    pair = [row["views"][0] for row in examples]
    assert all(set(item) == {"text", "domain"} for item in pair)
    assert all(data.request(**item).expression.depth == 1 + h for item in pair)
    labels = [
        {
            "depth": h,
            "group": "test",
            "root": op.value,
            "domain": domain,
            "view": 0,
            "answers": [
                {**r["annotations"][0], "target": r["target"], "partner": i}
                for i, r in enumerate(examples)
            ],
        }
    ]
    labels = json.loads(json.dumps(labels))

    def grade(name, output):
        return next(iter(score.observe({}, name, "fixed", [pair], labels, output, {})))[
            "metrics"
        ]

    answers = score.answer(None, pair, 1, False)
    exact = grade("exact", answers)
    assert exact["pair_root"] and exact["pair_joint"] and exact["equivalent"] == 1
    assert exact["disagreement"] == 0
    with pytest.raises(ValueError, match="outside"):
        grade("upward10", answers)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(52)
        reader = Upward(10, 8)
    fixed = score.answer(reader, pair, 2, False)
    blind = grade("upward10", fixed)
    assert blind["root"] == 0.5 and not blind["root_flip"]
    reader.rounds = 14
    assert score.answer(reader, pair, 2, False) == score.answer(reader, pair, 1, True)


def test_frozen_fit_grid():
    plan = read(data.CONFIG)
    index = read(data.PUBLIC / "design/index.json")
    require_hash(plan, index["config_sha256"], "configuration")
    for stage, n in (("pilot", 3), ("confirm", 5)):
        assert data.last_weights(stage, plan) == index["weights"][stage]
        assert len(score.jobs(plan, stage)) == 10 * n + 1
        assert len([k for k in score.contrasts(plan, stage) if k[-1] == "primary"]) == 4
