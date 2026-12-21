"""Exercise resume and immutable audit paths on smoke rows only."""

from pathlib import Path

import pytest
import torch

from blackstar.geometry.data import augment, graph_labels
from blackstar.geometry.lock import audit_cell, check_pairs, cpu_budgets
from blackstar.geometry.particles import spring_force
from blackstar.geometry.records import configuration, locked
from blackstar.geometry.tasks import cells
from blackstar.geometry.train import restore, run_fit
from blackstar.training import load


def equal(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key, value in left.items():
            equal(value, right[key])
    elif isinstance(left, (tuple, list)):
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize(
    "cell",
    [
        "graph_potential",
        "graph_augmented",
        "pendulum_hamiltonian",
        "harmonic_action_phase",
        "driven_balance",
    ],
)
def test_resume_full_state(tmp_path, cell):
    common = ("smoke", cell, 819)
    straight = tmp_path / "original"
    resumed = tmp_path / "resumed"
    first = run_fit(straight, *common)
    stop = run_fit(resumed, *common, stop_at=1)
    assert stop["step"] == 1 and not (resumed / "fit.json").exists()
    with pytest.raises(ValueError, match="mismatch"):
        run_fit(resumed, "smoke", "harmonic_data", 819, resume=True)
    repeated = run_fit(resumed, *common, resume=True)
    assert repeated == audit_cell(resumed, configuration(), *common)
    assert first["audit"] == repeated["audit"]
    assert first["curve"] == repeated["curve"]
    a, b = (load(path / "last.pt") for path in (straight, resumed))
    for state in (a, b):
        for k in ["seconds", "tokens_per_second", "update_ns"]:
            del state["log"][k]
    equal(a, b)
    for label in ["best", "last", "step_1"]:
        assert (
            first["checkpoints"][label]["weights_sha256"]
            == repeated["checkpoints"][label]["weights_sha256"]
        )
    with pytest.raises(FileExistsError):
        run_fit(resumed, *common, resume=True)
    with pytest.raises(ValueError, match="changed"):
        restore(straight / "best.pt", expected="0" * 64)


def test_no_holdouts_reachable_during_training(tmp_path, monkeypatch):
    used = []
    original = Path.read_bytes

    def guard(self):
        if self.name.endswith("_test.json.gz"):
            raise AssertionError("training accessed test groups")
        used.append(self.name)
        return original(self)

    monkeypatch.setattr(Path, "read_bytes", guard)
    run_fit(tmp_path / "check", "smoke", "harmonic_phase", 819)
    assert "smoke_development.json.gz" in used


def test_early_interruption_and_mismatched_checkpoint(tmp_path):
    cell = tmp_path / "partial"
    cell.mkdir()
    (cell / "step_1.tmp").write_bytes(b"unfinished")
    cell_id = ("smoke", "graph_message", 819)
    run_fit(cell, *cell_id, resume=True)
    assert len(list(tmp_path.glob("partial.interrupted-*/step_1.tmp"))) == 1
    path = cell / "step_1.pt"
    contents = path.read_bytes()
    path.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="changed"):
        audit_cell(cell, configuration(), *cell_id)


def test_paired_noise_and_cost_rule(tmp_path):
    cfg = configuration()
    rows = list(cells(cfg, "pilot"))
    assert len(rows) == 105 and len(list(cells(cfg, "confirm"))) == 175
    timing = {
        (name, s): {
            "meta": {"task": {"name": name, "stage": "pilot"}},
            "update_cpu_s": 2.0 if name.endswith("phase") else 1.0,
        }
        for name, s in rows
    }
    budget = cpu_budgets(cfg, timing)
    assert budget["steps"]["harmonic_phase"] == 150 and budget["steps"]["harmonic_data"] == 300
    pair = {
        method: run_fit(tmp_path / method, "smoke", f"graph_{method}", 819)
        for method in ("mlp", "augmented")
    }
    assert check_pairs(pair) == 1
    pair["mlp"]["meta"]["task"]["initial_sha256"] = "wrong"
    with pytest.raises(ValueError, match="unpaired"):
        check_pairs(pair)


def test_augmentation_targets_are_vectors():
    labels = graph_labels(locked("smoke_development")["train"]["graph"])
    for row in locked("smoke_banks")["819"]:
        _, q, f = labels[row["n"]]
        q1, f1 = augment(q, f, row["motion"])
        torch.testing.assert_close(spring_force(q1), f1, atol=1e-13, rtol=1e-13)
