"""Long transformations, deterministic feature controls and whole-motif dependence."""

import random
from collections import Counter
from pathlib import Path

import pytest
import torch

from blackstar.autonomy import programs_data, routes_data, routes_score
from blackstar.autonomy.evidence import collapse
from blackstar.autonomy.rewrites import Goal, proposals
from blackstar.autonomy.routing import distance, inputs
from blackstar.autonomy.search_score import recheck
from blackstar.geometry.records import read

PLAN = read(Path("configs/autonomy_routes.json"))


@pytest.mark.parametrize("catalog", list(routes_data.PANELS))
def test_long_witnesses_cover_distinct_motifs(catalog):
    pool = programs_data.Pool(set(), set(), set())
    for i, pattern in enumerate(routes_data.PANELS[catalog]):
        task, label = routes_data.draw(random.Random(123 + i), pattern, i, pool)
        assert label["motif"] == str(i)
        assert 6 <= len(label["witness"]) <= 11
        assert task["source"] != task["target"]
    assert len(pool.used) == len(routes_data.PANELS[catalog])


def _bag(tree):
    result = Counter([tree])
    for child in tree.children:
        result += _bag(child)
    return result


def test_unmatched_subtree_cost_includes_duplicate_occurrences():
    goal = Goal.read("(x+3)*(x+3)", "(x+3)**2", "real")
    options = proposals(goal.start)
    features = inputs(goal.start, goal.target, options, "value")
    costs = routes_score.Bag()(features)
    wanted = _bag(goal.target.tree)
    for row, action in zip(costs, options, strict=True):
        found = _bag(action.result.tree)
        count = sum((found - wanted).values()) + sum((wanted - found).values())
        assert row == 128 * count + distance(action.result, goal.target)
    assert torch.min(costs) == 0


@pytest.mark.parametrize("arm", ["bag", "beam_bag"])
def test_bag_ranking_keeps_verification_and_groups_proofs(arm):
    items = [
        {"source": f"(x+{a})*(x+{a})", "target": f"(x+{a})**2", "assumption": "real"}
        for a in (2, 5)
    ]
    data = {"different": items}
    reference = {
        "different": [
            {
                "group": str(a),
                "motif": "0",
                "witness": [["collect_square", [], item["target"]]],
                "coefficient": [
                    [str(n), str(c)]
                    for n, c in routes_data._canonical(item["source"], "x", "real")
                ],
            }
            for a, item in enumerate(items)
        ]
    }
    outputs = routes_score.predict(PLAN, arm, None, data, None)
    rows = list(routes_score.observe(PLAN, arm, "last", data, reference, outputs, None))
    for row in rows:
        if "proof" in row:
            assert recheck(row["proof"]) == 1
        row["seed"] = 0
    grouped = collapse(rows)
    assert len(grouped) == 3
    assert grouped["different", arm, 0, "0"]["views"] == 2
    assert grouped["different", arm, 0, "0"]["metrics"]["success"] == 1
    with pytest.raises(ValueError):
        routes_score.predict(PLAN, arm, object(), data, None)
