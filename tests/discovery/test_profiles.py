import json
from pathlib import Path

import pytest
import torch

from blackstar.conjecture.domains import Observation
from blackstar.conjecture.ir import identifier
from blackstar.discovery import data, study
from blackstar.discovery.config import config
from blackstar.discovery.external import bounds, verify_file
from blackstar.discovery.resources import supervise
from blackstar.discovery.storage import database, get, load
from blackstar.discovery.transfer import (
    Network,
    features,
    grammar_table,
    minibatch,
    propose,
    synthetic,
    weights,
)
from blackstar.discovery.verification import check_query


@pytest.mark.parametrize("name", ["smoke", "pilot", "qualification", "extended"])
def test_profiles_packaged_and_validated(name):
    assert config(name) == config(path=Path("configs/discovery") / (name + ".json"))
    for k, v in (
        ("candidate_budget", 0),
        ("width", 300),
        ("max_runtime", float("nan")),
        ("seeds", [17, 17]),
        ("workers", 1),
    ):
        with pytest.raises(ValueError):
            config(name, overrides={k: v})


def test_bank_provenance_and_hidden_metadata():
    cfg = {"profile": "smoke", "parents": 4, "per_family": 1, "domains": ["A", "B"]}
    cases = [e for d in "AB" for e in data.build(d, "smoke", 4, 1)]
    r = data.manifest(cases, cfg)
    assert len(data.validate(r)) == len(cases)
    r["examples"][0]["family"] = "revealed"
    r["digest"] = identifier(r["examples"])
    with pytest.raises(ValueError, match="reconstruction"):
        data.validate(r)
    obs = Observation("A", ((1,),))
    object.__setattr__(obs, "target", ("disclosed",))
    with pytest.raises(ValueError):
        features(obs)
    with pytest.raises(ValueError):
        features(cases[0])
    smoke = {e.ancestry[0] for e in cases}
    assert not smoke & {
        e.ancestry[0] for e in data.build("A", "qualification", 4, 1) if e.split == "test"
    }


def test_training_resume_matches_uninterrupted_and_frozen_core(tmp_path, monkeypatch):
    cfg = config(overrides={"width": 16, "checkpoint_every": 2})
    study.setup(cfg)
    bank = {(d, i): synthetic(32, 134 + i) for d in "AB" for i in range(2)}
    reference = database(tmp_path / "ref.sqlite")
    key = study.train(reference, bank, "B", "C7", 17, cfg, "bank")
    mid = get(reference, f"history/{key}/4")
    end = get(reference, f"history/{key}/8")
    assert end["shared_weights"] == mid["shared_weights"] and end["weights"] != mid["weights"]
    db = database(tmp_path / "resume.sqlite")
    original = study.save

    def interrupt(*args):
        original(*args)
        if args[2] == 2:
            raise InterruptedError

    monkeypatch.setattr(study, "save", interrupt)
    with pytest.raises(InterruptedError):
        study.train(db, bank, "B", "C7", 17, cfg, "bank")
    monkeypatch.setattr(study, "save", original)
    study.train(db, bank, "B", "C7", 17, cfg, "bank")
    model = Network(16)
    assert load(db, key, "bank", model) == 8 and weights(model) == end["weights"]
    db.execute("UPDATE states SET data=? WHERE k=?", (b"corrupt", key))
    with pytest.raises(ValueError, match="corrupt"):
        load(db, key, "bank", model)
    db.execute("DELETE FROM states WHERE k=?", (key,))
    with pytest.raises(ValueError, match="missing"):
        load(db, key, "bank", model, required=False)


def test_controls_gradients_legal_words_and_duplicate_cost():
    cfg = config()
    x, y = synthetic(32, 17)
    bank = {(d, i): (x, y) for d in "AB" for i in (0, 1)}
    a = minibatch(bank, "C3", "B", 0, cfg, 17)
    b = minibatch(bank, "C8", "B", 0, cfg, 17)
    assert a[0] == b[0] == "A" and torch.equal(a[1], b[1]) and not torch.equal(a[2], b[2])
    torch.manual_seed(19)
    net = Network(32)
    net(a[1], "A").mean().backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
    e = data.build("A", "smoke", 4, 1)[0]
    w = data.supervision(e)[1].terms
    proposals = propose(net, e.observation, grammar_table("A"), 16)
    assert len(proposals) == len(set(proposals)) == 16
    r = check_query(e, [None, w, w], cfg)
    assert [v[1] for v in r["events"]] == ["invalid", "verified", "duplicate"]
    assert check_query(e, [w] * 17, cfg)["status"] == "resource_limit"
    assert check_query(e, [w], cfg | {"max_degree": 1})["status"] == "resource_limit"
    assert check_query(e, [w], cfg | {"symbolic_seconds": 0})["status"] == "timeout"


def test_external_bounds_and_unsupported_proof(tmp_path):
    cfg = config()
    for expr in ("x**24*x**24", "2**24", "(x+x)*(x+x)"):
        with pytest.raises(ValueError):
            bounds(expr, cfg | {"max_degree": 2, "max_bits": 3, "max_nodes": 9})
    claim = tmp_path / "candidate.json"
    claim.write_text(
        json.dumps(
            {
                "version": "nexus-2",
                "operation": "verify",
                "inputs": {"check": "formally_proved", "candidate": "x", "reference": "x"},
            }
        )
    )
    with pytest.raises(ValueError):
        verify_file(claim, cfg)


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [({"memory_limit": 32}, "memory_limit"), ({"max_runtime": 0.01}, "timeout")],
)
def test_supervisor_preserves_limit_receipt(tmp_path, overrides, reason):
    with pytest.raises(SystemExit, match=reason):
        supervise(
            ["generate", "--output", str(tmp_path)], config(overrides=overrides), tmp_path
        )
    receipt = json.loads(next(tmp_path.glob("resources-*.json")).read_text())
    assert receipt["status"] == reason and receipt["sampled_peak_tree_mib"] > 0
