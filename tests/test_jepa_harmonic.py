"""Smoke-only causal, pairing, physical, negative and integrity checks."""

from copy import deepcopy

import pytest
import torch

from blackstar.composition.physics_data import clock_input, decode_array
from blackstar.composition.train import cell
from blackstar.generalization.train import digest_weights
from blackstar.geometry.dynamics import objective, predict_segment
from blackstar.jepa import harmonic, harmonic_score
from blackstar.jepa.analysis import selection
from blackstar.jepa.design import ARMS, Study, derangement
from blackstar.jepa.harmonic_data import record_group
from blackstar.jepa.training import Factory, Run, backbone, expand_shuffle
from blackstar.training import initialize


@pytest.fixture(scope="module")
def run():
    return Run(Study("harmonic"), "smoke")


def test_exposure_and_negative_integrity(run):
    first = run.banks["1099"]
    for ids, p in zip(first["order"], first["shuffle"], strict=True):
        assert sorted(p) == list(range(16))
        assert all(ids[j] // 4 != ids[i] // 4 for i, j in enumerate(p))
    assert sorted(first["order"][0] + first["order"][1]) == list(range(32))
    with pytest.raises(ValueError):
        record_group([{"radius": 3, "k": 100}], {3})
    import random

    with pytest.raises(ValueError):
        derangement([0, 0], random.Random(3))
    assert expand_shuffle([1, 0], 4).tolist() == [2, 3, 0, 1]
    with pytest.raises(ValueError):
        expand_shuffle([1, 0], 3)


def test_training_never_reads_test_inputs_or_labels(monkeypatch):
    data = Study.data

    def traced(self, stage, part):
        assert part in ("development", "banks")
        return data(self, stage, part)

    monkeypatch.setattr(Study, "data", traced)
    Run(Study("harmonic"), "smoke")


@pytest.mark.parametrize("system", ["rate", "harmonic", "flow"])
def test_observable_loss_and_context_separation(tmp_path, run, system):
    task = run.task(tmp_path, system + "-joint", 1099)
    initialize(task.cfg)
    model = task.factory()
    source = deepcopy(task.work.train)
    ids = task.bank[0]
    net = backbone(model)
    loss = source.base(net, ids)
    s = source.start[ids]
    k = source.k[ids]
    y = source.states[ids]
    if system == "harmonic":
        t = torch.zeros_like(k)
        original = objective(
            "harmonic", "balance", t, predict_segment(net, t, s, 0.1, 4), y, 0.1, 0.2
        )
    elif system == "flow":
        aug = torch.cat((y[:, :9], k[:, None].expand(-1, 9, 1)), 2)
        original = (net(aug[:, 0], 0.1, 8) - aug).square().mean()
    else:
        original = net.loss(s, k, None, None, source.times, y[:, source.horizons])
    assert torch.equal(loss, original)
    x, c, _, _ = source.pair(ids, source.horizons)
    expected = model.predict(x, task.work.tau, c)
    source.states.fill_(float("nan"))
    x, c, _, _ = source.pair(ids, source.horizons)
    assert torch.equal(model.predict(x, task.work.tau, c), expected)


@pytest.mark.parametrize("system", ["harmonic", "flow", "rate"])
def test_deterministic_recovery_and_legacy_extraction(run, tmp_path, system):
    name = system + "-joint"
    full = cell(run, tmp_path / "direct", name, 1099)
    cell(run, tmp_path / "restart", name, 1099, stop_at=1)
    resumed = cell(run, tmp_path / "restart", name, 1099, resume=True)
    for key in (
        "backbone_final",
        "history_sha256",
        "rng_sha256",
        "optimizer_sha256",
        "objective_gradients",
    ):
        assert full[key] == resumed[key]
    for key, value in full["checkpoints"].items():
        assert value["weights_sha256"] == resumed["checkpoints"][key]["weights_sha256"]
    from blackstar.composition.train import restore

    model, _ = restore(
        run,
        tmp_path / "restart" / (name + "-1099") / "last.pt",
        resumed["checkpoints"]["last"]["file_sha256"],
        name,
        1099,
    )
    original = harmonic.build(system, run.plan["systems"][system]).double()
    original.load_state_dict(model.backbone.state_dict(), strict=True)
    assert digest_weights(original) == resumed["backbone_final"]
    with pytest.raises(ValueError, match="digest"):
        restore(run, tmp_path / "restart" / (name + "-1099") / "last.pt", "0" * 64, name, 1099)


def test_analytic_rotation_reproduces_reference_without_reading_it(run):
    panel = run.study.data("smoke", "inputs")["variable"]["joint"]
    raw = harmonic_score.infer(run.plan, "smoke", "rate", panel, None, "rotation")
    start, _ = clock_input(panel, "variable")
    result = decode_array(raw["path"])
    assert torch.equal(result[:, 0], start)
    target = run.study.data("smoke", "reference")["variable"]["joint"]
    metrics, _ = harmonic_score.Grader(run, "rate", None, "rotation").grade(panel, target, raw)
    for metric in (
        "state_nrmse",
        "symplectic_defect",
        "rate_error",
        "absolute_drift",
        "true_energy_drift",
    ):
        assert metrics[metric].max() < 1e-12


def test_matched_weights_exposure_and_detached_final(tmp_path, run):
    fits = [cell(run, tmp_path, "harmonic-" + a, 1099) for a in (*ARMS, "light", "heavy")]
    plan = {**run.plan, "systems": {"harmonic": run.plan["systems"]["harmonic"]}}
    Factory.audit("smoke", fits, plan)
    assert fits[0]["backbone_final"] != fits[1]["backbone_final"]
    fits[3]["backbone_final"] = "changed"
    with pytest.raises(ValueError, match="detached"):
        Factory.audit("smoke", fits, plan)


def test_selection_tie_goes_to_smallest_weight_and_budget_uses_pilot_only(run):
    plan = run.study.plan()
    records = []
    scores = []
    for system, spec in plan["systems"].items():
        for arm in (*ARMS, "light", "heavy"):
            records.extend(
                {"name": f"{system}-{arm}", "snapshot_cpu_s": {"last": cost}}
                for cost in [2, 2, 300]
                if arm != "base"
            )
            if arm == "base":
                records.extend(
                    {"name": f"{system}-{arm}", "snapshot_cpu_s": {"last": 1}} for _ in range(3)
                )
            scores.append(
                {
                    "system": system,
                    "panel": spec["primary"],
                    "arm": arm,
                    "budget": "last",
                    "state_nrmse": 1.0,
                }
            )
    chosen = selection(plan, records, scores, harmonic_score)
    assert set(chosen["weights"].values()) == {0.001}
    assert chosen["prefixes"]["flow-base"] == 300
    assert chosen["prefixes"]["flow-joint"] == 150


def test_stationary_wrong_motion_passes_energy_check(run):
    rows = run.study.data("smoke", "inputs")["unit"]["scale"]
    raw = harmonic_score.infer(run.plan, "smoke", "harmonic", rows, None, "stationary")
    truth = run.study.data("smoke", "reference")["unit"]["scale"]
    metrics, _ = harmonic_score.Grader(run, "harmonic", None, "stationary").grade(
        rows, truth, raw
    )
    assert metrics["sentinel_energy_verified"].min() == 1
    assert metrics["through_32_nrmse"].min() > 1
    assert metrics["frequency_error"].min() > 0.99
