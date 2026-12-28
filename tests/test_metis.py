"""No fresh study outcome is used as a correctness fixture."""

from dataclasses import replace
from math import log

import numpy as np
import pytest
import torch

from blackstar.autonomy.search_score import recheck
from blackstar.composition.derivations import Limits
from blackstar.discovery import storage
from blackstar.metis import physics, proofs
from blackstar.metis.analysis import calibration, grouped, holm, join, risk_curve, sign_test
from blackstar.metis.evaluation import deploy, infer
from blackstar.metis.experiment import summary
from blackstar.metis.model import Router, choose, objective
from blackstar.metis.state import DIM, FEATURES, batch, observe
from blackstar.metis.training import Data, fit


def problem():
    return proofs.Problem("2*(x+3)", "2*x+6", "real")


def test_state_boundary():
    state = observe(problem())
    assert all(len(v) == DIM for v in FEATURES.values())
    assert state == observe(proofs.Problem("2*(y+3)", "2*y+6", "real"))
    for actions in ((), ("unknown",), ("sparse",), ("edit", "edit")):
        with pytest.raises(ValueError):
            observe(problem(), actions)
    with pytest.raises(ValueError):
        replace(state, features=(float("nan"),) * DIM)
    with pytest.raises(TypeError):
        observe({"source": "x", "target": "x", "future": 1})
    with pytest.raises(ValueError):
        physics.History(((0, 0, 0),))
    h, ref = physics.episode(np.random.default_rng(999), 1, 6, 0.1)
    state = observe(h)
    ref.trajectory[:] = np.nan
    assert state == observe(h)
    with pytest.raises(TypeError):
        observe(ref)


@pytest.mark.parametrize("width", [32, 64, 128])
def test_one_pass_independent_outputs_and_gradients(width):
    state = observe(problem())
    x, ids, mask = batch([state, observe(problem(), ("edit",))])
    model = Router(width)
    logits, c = model(x, ids, "proof")
    assert logits.shape == c.shape == (2, len(proofs.ACTIONS))
    assert ((c > 0) & (c < 1)).all()
    decision = choose(torch.ones_like(logits), c, mask)
    assert decision.probability[0].sum() > 1 and decision.preference[1, 4] == 1
    assert decision.index.tolist() == [0, 4]
    logits.retain_grad()
    c.retain_grad()
    y = torch.zeros_like(c)
    y[0, :2] = 1
    loss = objective(logits, c, y, torch.zeros_like(y), mask)
    loss.backward()
    assert not logits.grad[~mask].any() and not c.grad[~mask].any()
    for layer in (model.encoder, model.actions, model.readout):
        assert all(
            p.grad.isfinite().all() and p.grad.abs().sum() > 0 for p in layer.parameters()
        )
    if width == 32:
        assert sum(p.numel() for p in model.parameters()) < 100000


def test_masks_ties_abstention_and_missing_targets():
    logits = torch.tensor([[0.0, 0.0, 100.0]], requires_grad=True)
    cost = torch.tensor([[0.8, 0.2, 0.1]], requires_grad=True)
    ok = torch.tensor([[True, True, False]])
    assert choose(logits, cost, ok).index.item() == 0
    assert choose(logits, cost, ok, penalty=0.5).index.item() == 1
    assert choose(logits, cost, ok, threshold=0.51).index.item() == -1
    with pytest.raises(ValueError):
        choose(logits, cost, ~torch.ones_like(ok))
    missing = torch.full_like(logits, float("nan"))
    with pytest.raises(ValueError):
        objective(logits, cost, missing, missing, ok)
    # A failed bounded attempt can supervise success with no exact runtime.
    y = missing.clone()
    y[0, 1] = 0
    l = objective(logits, cost, y, missing, ok)
    assert l.item() == pytest.approx(log(2))
    l.backward()
    assert logits.grad.tolist() == [[0, 0.5, 0]] and cost.grad is None


def test_search_authority_and_failure_attribution():
    p = proofs.Problem("x*(x+3)/x", "x+3", "real")
    with pytest.raises(ValueError, match="ASSUMPTION"):
        proofs.execute(p, "edit", {})
    solved = proofs.execute(replace(p, assumption="nonzero"), "edit", {})
    assert solved["success"] and solved["calls"] == 2
    proof = solved["proof"]
    proof["steps"][0]["rule"] = "commute"
    with pytest.raises(ValueError):
        recheck(proof)
    failed = proofs.execute(problem(), "edit", {}, Limits(1, 1))
    assert not failed["success"] and failed["reason"] == "node budget"
    assert failed["verification"] == "unresolved" and not failed["completed"]


def test_no_second_chance_or_execution_on_abstention():
    state = observe(problem(), ("edit",))
    i, p, c = infer(Router(), state, "metis", {})
    assert proofs.ACTIONS[i] == "edit"
    result = deploy("proof", [(problem(), {})], {}, lambda _: (i, p, c), "metis", True)[0]
    assert result["outcome"]["success"] and result["outcome"]["search_calls"] == 2
    declined = deploy("proof", [(problem(), {})], {}, lambda _: (-1, p, c), "selective", True)[
        0
    ]
    assert "outcome" not in declined and declined["action"] is None


def test_clock_clean_limit_and_reference():
    h, ref = physics.episode(np.random.default_rng(432), 0, 9, 0.0)
    q, v, _ = h.samples[0]
    w = ref.theta[0] ** 0.5
    t = 8 * physics.DT + physics.STEP * np.arange(1, 41)
    np.testing.assert_allclose(
        ref.trajectory[:, 0], q * np.cos(w * t) + v * np.sin(w * t) / w, atol=1e-10
    )
    for method in ("linear", "sparse"):
        out = physics.execute(h, method, {}, ref)
        assert out["success"] and out["metrics"]["phase"] < 1e-6
        assert out["metrics"]["force"] < 1e-9 and out["metrics"]["balance"] < 1e-6
    bad = replace(ref, forces=-ref.forces)
    assert not physics.execute(h, "sparse", {}, bad)["success"]


def test_disjointness_and_construction():
    counts = {"train": 5, "development": 2, "calibration": 2, "confirmation": 3}
    data, _ = proofs.bank(counts, 4)
    for field in ("shapes", "polynomial", "route", "parent"):
        seen = set()
        for rows in data.values():
            for _, meta in rows:
                keys = set(meta[field]) if field == "shapes" else {str(meta[field])}
                assert keys.isdisjoint(seen)
                seen.update(keys)
    data, _ = physics.bank(counts, 8)
    groups = [m["group"] for rows in data.values() for _, _, m in rows]
    assert len(set(groups)) == len(groups)
    assert all(m["family"] >= 4 for _, _, m in data["confirmation"])


@pytest.mark.parametrize("arm", ["metis", "pretrain", "frozen", "jepa_joint", "jepa_shuffled"])
def test_resume_does_not_change_weights(arm):
    gen = torch.Generator().manual_seed(9)
    train = {}
    for domain, state in [
        ("proof", observe(problem())),
        ("clock", observe(physics.episode(np.random.default_rng(19), 0, 6, 0.0)[0])),
    ]:
        x, ids, mask = batch([state] * 6)
        y = torch.randint(0, 2, mask.shape, generator=gen).float()
        cost = torch.rand(mask.shape, generator=gen)
        train[domain] = Data(x, ids, mask, y, cost, x[:, None])
    a, b = storage.database(":memory:"), storage.database(":memory:")
    args = train, train, "clock", arm, 41, 8
    baseline, _ = fit(a, *args)
    fit(b, *args, stop=3)
    fit(b, *args)
    resumed, _ = fit(b, *args, require=True)
    for k, v in baseline.state_dict().items():
        assert torch.equal(v, resumed.state_dict()[k])
    with pytest.raises(ValueError, match="incompatible"):
        fit(b, *args, width=64)
    a.close()
    b.close()


def fake(rows):
    return [
        {
            "key": i,
            "outcomes": {
                a: {
                    "success": bool(j in wins),
                    "calls": 1,
                    "expansions": 0,
                    "candidates": 1,
                    "rss": 100,
                    "cpu": 1.0,
                }
                for j, a in enumerate(physics.ACTIONS)
            },
        }
        for i, wins in enumerate(rows)
    ]


def test_fixed_frozen_oracle_and_missing():
    dev = summary("clock", fake([[0], [0, 1], []]))
    assert dev["fixed"] == "sparse"
    data = fake([[1], [1], [0], []])
    test = summary("clock", data, dev["fixed"])
    assert test["oracle"] == 0.75 and test["headroom"] == 0.5
    assert test["unique"][:2] == [1, 2] and test["rescue"][1][0] == 0.5
    data[0]["outcomes"]["linear"]["success"] = None
    with pytest.raises(ValueError):
        summary("clock", data)
    with pytest.raises(ValueError, match="unpaired"):
        join("clock", data[:1], [{"records": [{"key": "incorrect"}]}])


def test_calibration_and_grouped_comparison():
    r = calibration([0, 0.5, 0.5, 1], [0, 1, 0, 1])
    assert r["brier"] == 0.125 and r["ece"] == 0 and r["nll"] == pytest.approx(log(2) / 2)
    assert len(risk_curve(np.array([0.2, 0.2, 0.9]), np.array([1, 0, 1]))) == 2
    x = grouped([[1, 1, -1], [0, 0, -1]], ["a", "a", "b"])
    assert x.tolist() == [0.5, -1] and sign_test(x) == 0.75
    assert holm([0.04, 0.01]) == [0.04, 0.02]
