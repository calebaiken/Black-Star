import pytest
import torch

from blackstar.composition.design import Study
from blackstar.composition.interactions import Interaction
from blackstar.composition.physics_data import clock_input, decode_array, graph_input
from blackstar.composition.physics_infer import (
    clock_metrics,
    clock_rollout,
    graph_metrics,
    graph_rollout,
    symmetry,
)
from blackstar.composition.physics_tasks import budget
from blackstar.composition.potentials import PotentialMap
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep
from blackstar.composition.witness import escape_witness
from blackstar.geometry.records import read

STUDY = Study("physics")


def test_half_step_and_frequency_rate_are_different_metrics():
    inputs = STUDY.data("smoke", "test")
    for system in ("duffing", "unit", "variable"):
        panel = inputs[system]["scale"]
        z, k = clock_input(panel["inputs"], system)
        labels = decode_array(panel["targets"]["states"])
        errors = []
        for control in ("verlet", "half"):
            y, stats, calls = clock_rollout(system, z, k, 0.1, 6, control=control)
            assert calls == (48 if control == "verlet" else 96)
            assert stats["symplectic_defect"].max() < 1e-12
            scores = clock_metrics(system, y, labels, k, 0.1, 3, control=control)
            errors.append(scores["state_nrmse"].mean())
            if system != "duffing":
                assert scores["rate_error"].max() == 0
                assert scores["frequency_error"].min() > 0
        assert errors[1] < 0.3 * errors[0]


def test_sufficient_escape_and_inconclusive_negative():
    model = PotentialMap("bounded", 4).double()
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    for p, expected in ((2.0, "VERIFIED"), (0.1, "INCONCLUSIVE")):
        z = torch.tensor([[0.0, p]], dtype=torch.float64)
        y, _, _ = clock_rollout("duffing", z, torch.ones_like(z[:, :1]), 0.1, 6, net=model)
        result = escape_witness(model, y, 0.1)
        assert result["certificate"]["outcome"] == expected
        assert result["refinement"]["2"]["max_gap"] < 1e-12


def test_ambiguity_bound_and_source_covariance():
    section = STUDY.data("smoke", "test")["graph"]["shape"]
    batch, alpha = graph_input(section["inputs"][:1])
    labels = section["targets"]["3"]
    paths = {k: decode_array(v) for k, v in labels.items()}
    net = Interaction("symmetric").double()
    y, stats, calls = graph_rollout(batch, alpha, 0.04, 6, net=net)
    assert calls == 12
    out = graph_metrics(
        batch, alpha, y, paths["states"], "exponential", net=net, paired=paths["paired"]
    )
    assert out["two_law_mean_rmse"] >= out["ambiguity_bound"] > 0
    assert out["momentum_drift"] < 1e-12 and stats["reversibility_rmse"] < 1e-12
    assert symmetry(batch, alpha, 0.04, net)["combined"]["force_normalized"][0] < 1e-10
    with pytest.raises(ValueError):
        graph_rollout(batch, alpha, 0.04, 6, net=net, law="algebraic")


def test_mechanical_smoke_and_lock(tmp_path):
    run = Run(STUDY, "smoke")
    root, ledger = tmp_path / "run", tmp_path / "locked"
    sweep(run, root, interrupt=True)
    sealed = seal(run, root, ledger)
    assert sealed["fits"] == 26 and sealed["updates"] == 104
    fits = read(ledger / "training.json.gz")
    for f in fits:
        assert f["resumed"]
        if "equal_forces" in f["snapshots"]:
            assert f["snapshots"]["equal_forces"] * f["extra"]["force_calls_per_start"] == 4
    for i, f in enumerate(fits):
        f["snapshot_cpu_s"]["last"] = float(1 + i)
    timing = budget(STUDY.configuration(), fits * 3)
    assert set(timing["prefixes"]) == {f["name"] for f in fits}
    assert min(timing["prefixes"].values()) < 300 == max(timing["prefixes"].values())
    score(Locked(run, root, ledger), tmp_path / "raw")
    report = analyze(run, tmp_path / "raw", ledger, tmp_path / "report")
    assert report["all_numerical_screens_pass"]
    assert len(report["primary"]) == 11
    assert report["primary"]["B4"]["budget"] == "equal_forces"
    assert len(read(tmp_path / "report" / "witnesses.json")) == 2
