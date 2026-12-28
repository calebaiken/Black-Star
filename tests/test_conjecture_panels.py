from dataclasses import replace

import pytest
import sympy as sp
import torch

from blackstar.conjecture import panel_run
from blackstar.conjecture.domains import Observation
from blackstar.conjecture.ir import Parts
from blackstar.conjecture.panel_metrics import aggregate, score
from blackstar.conjecture.panel_models import Search, fit
from blackstar.conjecture.panel_trials import trial
from blackstar.conjecture.panel_verify import grade, wedge
from blackstar.conjecture.panels import (
    PANEL_SEED,
    audit,
    construct,
    euler,
    expression_key,
    historical_targets,
    orbit,
    panel,
    polynomial_field,
    program_terms,
    reachable,
    restore,
)
from blackstar.geometry.records import publish, read


def example(domain, split="S0", draw=1):
    return construct(domain, split, PANEL_SEED, draw)


def test_manifest_replay_and_semantic_partitions():
    rows = panel()
    records = [e.record(historical_targets()) for e in rows]
    assert panel_run.validate_records(records) == rows
    assert all(restore(r) == e for r, e in zip(records, rows))
    assert {"N0", "N1", "N2"} == {r["novelty"] for r in records}
    assert all(r["split"] != "S6" for r in records)
    assert {r["reachability"] for r in records if r["split"] == "S5"} == {"unreachable"}
    assert audit(rows) == len({r["id"] for r in records})
    records[0]["observability"]["rows"] += 1
    with pytest.raises(ValueError, match="manifest"):
        panel_run.validate_records(records)


def test_injected_polynomial_equivalents_with_disjoint_declared_parents():
    x, y, u, v = sp.symbols("x y u v")
    first = (x + y) ** 2 * x
    # Expansion, permutation, renaming, nonzero scaling and additive shift.
    second = 17 - 3 * sp.expand((u + v) ** 2 * v)
    assert expression_key(first, (x, y)) == expression_key(second, (u, v))

    def case(expr, variables, split, speed):
        terms = tuple((i, j, int(c)) for (i, j), c in sp.Poly(expr, *variables).terms())
        e = example("B", split)
        field = polynomial_field(terms, speed)
        return replace(
            e,
            system=field,
            target=terms,
            ancestry=(split,),
            observation=Observation("B", ((2, 1, *field.at(2, 1)),)),
        )

    with pytest.raises(ValueError, match="cross-partition"):
        audit([case(first, (x, y), "train", 1), case(second, (u, v), "S2", 7)])


def test_injected_equivalent_partition_restrictions():
    a, b = example("A", "train"), example("A", "S4")
    parts = (Parts(2, 6, 2, (0,)),)
    expanded = (Parts(6, 6), Parts(2, 2), Parts(4, 4))

    def inject(row, system):
        return replace(row, system=system, target=euler(system), ancestry=(row.split,))

    with pytest.raises(ValueError, match="cross-partition"):
        audit([inject(a, parts), inject(b, expanded)])


def test_injected_common_target_parent_and_observation():
    a, b = example("B", "train"), example("B", "S7")
    assert orbit("B", a.target) != orbit("B", b.target)
    with pytest.raises(ValueError, match="cross-partition root"):
        audit([a, replace(b, ancestry=(*b.ancestry, *a.ancestry))])
    with pytest.raises(ValueError, match="cross-partition observation"):
        audit([a, replace(b, observation=a.observation)])
    # Replanting the same target in a field with a different speed changes the system.
    with pytest.raises(ValueError, match="cross-partition root"):
        audit([a, replace(b, target=a.target, system=polynomial_field(a.target, 17))])
    with pytest.raises(ValueError, match="cross-partition root"):
        audit([replace(a, target=b.decoy, system=polynomial_field(b.decoy, 1)), b])


@pytest.mark.parametrize("domain", ["A", "B"])
def test_alias_survives_observation_but_fails_exact_verifier(domain):
    e = example(domain, "S7")
    status, decoy = reachable(domain, e.decoy)
    assert status == "reachable"
    prefix, _, verified = grade(e.system, e.observation, decoy)
    assert prefix and not verified
    assert reachable(domain, e.target)[0] == "unreachable"
    assert reachable(domain, None) == ("unknown", None)
    e = example(domain)
    _, truth = reachable(domain, e.target)
    assert grade(e.system, e.observation, truth) == (True, True, True)
    assert orbit(domain, program_terms(truth)) == orbit(domain, e.target)
    assert not wedge(((1, 0, 1),), ((1, 0, 2), (0, 0, 3)))
    assert wedge(((1, 0, 1),), ((0, 1, 1),))


def test_failures_and_duplicates_consume_raw_budget(monkeypatch):
    e = example("A")
    _, c = reachable("A", e.target)
    search = Search("A", "shortest", None, [])

    def stream(*args):
        yield from [
            (None, None),
            (c.terms, None),
            (c.terms, None),
            ((0,), None),
            (c.terms, None),
        ]

    monkeypatch.setattr(search, "stream", stream)
    receipt = trial(e, search, 11, 4, None)
    assert [v[2] for v in receipt["events"]] == ["invalid", "verified", "duplicate", "invalid"]
    r = score(receipt, 4)
    assert (r["raw"], r["verifier_calls"], r["first_rank"], r["rr"]) == (4, 1, 2, 0.5)
    assert score(receipt, 1)["censored"]


def test_late_verification_is_charged_and_censored(monkeypatch):
    import time

    from blackstar.conjecture import panel_trials

    e = example("A")
    search = Search("A", "A0", None, [])
    _, c = reachable("A", e.target)

    def stream(*args):
        yield c.terms, 0.99

    def slow(*args):
        time.sleep(0.04)
        return True, True, True

    monkeypatch.setattr(search, "stream", stream)
    monkeypatch.setattr(panel_trials, "grade", slow)
    r = score(trial(e, search, 1, None, 0.02))
    assert r["verifier_calls"] == r["censored"] == r["timeout"] == 1
    assert r["first_valid_s"] is None and r["restricted_time_s"] == 0.02
    assert aggregate([r])["discovery"] == 0


def test_freeze_precedes_s6_and_detects_changed_weights(tmp_path, monkeypatch):
    from hashlib import sha256

    from blackstar.conjecture.ir import identifier

    p = {
        "grammar": {},
        "preprocessing": "fixed",
        "raw_budgets": [1],
        "wall_seconds": 0.01,
        "models": {},
        "training": {},
        "seeds": [1],
    }
    monkeypatch.setattr(panel_run, "registered", lambda _: (p, []))
    monkeypatch.setattr(panel_run, "ATOMS", {"A": ()})
    monkeypatch.setattr(panel_run, "TRAINED", ("A1",))
    with pytest.raises(FileNotFoundError):
        panel_run.release_challenge(tmp_path, tmp_path)
    assert not (tmp_path / "challenge.json").exists()
    key = "A-A1-1"
    (tmp_path / "weights").mkdir()
    w = tmp_path / "weights" / (key + ".pt")
    w.write_bytes(b"weights")
    receipt = {"file_sha256": sha256(w.read_bytes()).hexdigest()}
    publish(tmp_path / "fits" / (key + ".json"), receipt)
    seal = {
        "registration": identifier(p),
        "source": panel_run.code_keys(),
        "grammar": {},
        "preprocessing": "fixed",
        "budgets": [[1], 0.01],
        "hyperparameters": {},
        "optimizer": {},
        "fits": {key: receipt},
    }
    publish(tmp_path / "fit-lock.json", seal)
    assert panel_run.validate_lock(tmp_path, p) == read(tmp_path / "fit-lock.json")
    w.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checkpoint"):
        panel_run.release_challenge(tmp_path, tmp_path)


def test_matched_training_controls_and_checkpoint_state():
    panel_run.init_cpu()
    data = panel_run.training_data(panel(("train",)), "A")
    a, shuffled = fit("A", "A2", 17, data)
    b, normal = fit("A", "A5", 17, data)
    assert shuffled["initial"] == normal["initial"]
    assert shuffled["batch_digest"] == normal["batch_digest"]
    assert shuffled["weights"] != normal["weights"]
    assert shuffled["training_exposure"] == normal["training_exposure"] == 192
    assert normal["gradient_trained_parameters"] > 0
    a.load_state_dict(b.state_dict())
    assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
