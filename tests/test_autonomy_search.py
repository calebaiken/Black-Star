"""Independent small identities. No registered scientific cases in these fixtures."""

import copy
import json
from dataclasses import asdict, replace

import pytest
import torch

from blackstar.autonomy import search, search_data, search_score
from blackstar.autonomy.rewrites import Goal, Term, proposals, verify
from blackstar.autonomy.routing import DEFAULT, METHODS, Policy, solve
from blackstar.composition.derivations import Limits
from blackstar.composition.expressions import parse
from blackstar.geometry.records import publish, read


@pytest.mark.parametrize(
    "text,expected",
    [
        ("x*(x+7)/x", "ASSUMPTION_DEPENDENT"),
        ("x/0", "DOMAIN_VIOLATION"),
        ("x**3", "UNSUPPORTED"),
        ("x+y", "UNSUPPORTED"),
        ("x+", "MALFORMED"),
        ([], "MALFORMED"),
        ("print(x)", "UNSUPPORTED"),
    ],
)
def test_refusal_precedes_ranking(text, expected):
    result = solve(text, "x+7", "real", "edit")
    assert result["outcome"] == expected
    assert result["obligations"] and not result["path"] and result["calls"] == 0


def test_domain_survives_cancellation():
    goal = Goal.read("x*(x+7)/x", "x+7", "nonzero")
    step = next(p for p in proposals(goal.start) if p.rule == "cancel_divisor")
    checked = verify(goal.start, step, goal.context)
    assert checked.accepted
    full = Goal.read("x+7", "x+7", "real").context
    assert not verify(goal.start, step, full).accepted
    for invalid in (
        replace(step, rule="commute"),
        replace(step, address=(False,)),
        replace(step, result=Term(parse("x+8"))),
    ):
        assert not verify(goal.start, invalid, goal.context).accepted
    outcome = solve("x*(x+7)/x", "x+7", "positive", "edit")
    assert outcome["context"]["positive"] == ("x",)
    assert outcome["outcome"] == "VERIFIED"


@pytest.mark.parametrize("method", METHODS)
def test_equal_budgets_do_not_certify_false_claims(method):
    name = method.removeprefix("beam_")
    model = Policy(name, 8) if name in ("rank", "value") else None
    result = solve("(x+2)**2", "x**2+4", "real", method, Limits(3, 4), model)
    assert result["outcome"] == "INCONCLUSIVE"
    assert 1 <= result["nodes"] <= 3
    assert 1 <= result["calls"] == len(result["attempts"]) <= 4
    assert not result["path"] and result["obligations"]
    for attempt in result["attempts"]:
        assert attempt["legal"] and attempt["report"]["outcome"] == "VERIFIED"


def test_no_assumed_backtracking_or_claim_for_unchanged_form():
    assert solve("x+7", "x+7", "positive", "outer")["outcome"] == "UNCHANGED"
    state = solve("3*(x+5)", "3*x+15", "real", "breadth", Limits(3, 1))
    assert state["calls"] == state["nodes"] == 1 and state["reason"] == "verification budget"
    with pytest.raises(ValueError):
        solve("x+7", "7+x", "real", "beam_value", model=Policy("rank", 10))
    with pytest.raises(ValueError):
        solve("x+7", "7+x", "real", "unknown")


def test_witness_and_cost_to_go_are_separate():
    chain = ["5*(x+4)", "5*x+5*4", "5*x+20"]
    states, steps, _ = search_data.witness(chain, "x", "real")
    assert [a[0] for a in steps] == ["distribute_right", "fold"]
    assert [search_data.remaining(t, states[-1]) for t in states] == [2, 1, 0]
    assert search_data.remaining(states[-1], states[0]) == 3
    with pytest.raises(ValueError, match="invalid hand-written identity"):
        search_data.witness(chain[:-1] + ["5*x+19"], "x", "real")


@pytest.mark.parametrize("kind", ["rank", "value"])
def test_padding_cannot_supervise_or_choose_a_fictitious_move(kind):
    rows = []
    for text, target in [("3*(x+2)", "3*x+6"), ("x+8", "8+x")]:
        goal = Goal.read(text, target, "real")
        costs = [search_data.remaining(p.result, goal.target) for p in proposals(goal.start)]
        rows.append({"source": text, "target": target, "assumption": "real", "costs": costs})
    x, y = search._data(rows, kind)
    assert (y < 0).any()
    model = Policy(kind, 8)
    loss, hit = search.objective(model, x, y)
    assert torch.isfinite(loss) and 0 <= hit <= 1
    rebuilt = [
        search.objective(
            model, x[i : i + 1, : len(r["costs"])], y[i : i + 1, : len(r["costs"])]
        )[0]
        for i, r in enumerate(rows)
    ]
    torch.testing.assert_close(loss, torch.stack(rebuilt).mean())
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())
    assert any(p.grad.abs().sum() > 0 for p in model.parameters())


def _proof():
    question = {"source": "5*(x+4)", "target": "5*x+20", "assumption": "real"}
    reference = {"coefficient": [["1", "5"], ["0", "20"]]}
    result = json.loads(json.dumps(solve(**question, method="edit")))
    assert result["outcome"] == "VERIFIED"
    return question, result, reference


def test_inspection_rechecks_even_syntactically_legal_proofs(tmp_path):
    q, res, ref = _proof()
    p = search_score.audit_trace(q, res, ref, asdict(DEFAULT))
    assert search_score.recheck(p) == 2
    for key, value in [("rule", "factor_left"), ("address", [1]), ("legal", False)]:
        forged = copy.deepcopy(p)
        forged["steps"][0][key] = value
        with pytest.raises(ValueError):
            search_score.recheck(forged)
    for layer, key, value in [
        ("step", "justification", "guessed"),
        ("report", "evidence", ["unverified"]),
    ]:
        forged = copy.deepcopy(p)
        forged["steps"][0][layer][key] = value
        with pytest.raises(ValueError):
            search_score.recheck(forged)
    row = {
        "proof": p,
        "panel": "toy",
        "seed": 1,
        "arm": "edit",
        "group": "a",
        "reason": "target reached",
        "metrics": {"rejected": 0},
    }
    search_score.diagnostics([row, {**row, "seed": 2}], tmp_path)
    path = tmp_path / "proofs.json.gz"
    assert search_score.replay_proofs(path) == {
        "verified_unique_proofs": 1,
        "rechecked_steps": 2,
    }
    bundle = read(path)
    bundle["runs"][0][-2] = None
    publish(tmp_path / "broken.json.gz", bundle)
    with pytest.raises(ValueError):
        search_score.replay_proofs(tmp_path / "broken.json.gz")


def test_trace_rejects_tampering():
    q, r, ref = _proof()
    for altered in [
        {"path": [-2, -1]},
        {"path": [1]},
        {"context": {}},
        {"nodes": 13},
        {"calls": 0},
        {"obligations": ["unresolved"]},
    ]:
        with pytest.raises(ValueError):
            search_score.audit_trace(q, r | altered, ref, asdict(DEFAULT))
    r["attempts"][0]["step"]["result"] = "x-99"
    with pytest.raises(ValueError, match="coefficient"):
        search_score.audit_trace(q, r, ref, asdict(DEFAULT))
