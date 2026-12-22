from pathlib import Path

import pytest

from blackstar.composition.design import Study
from blackstar.composition.train import Run, cell, inspect, restore, seal, sweep
from blackstar.geometry.records import read


def test_math_fit_cannot_load_holdouts(monkeypatch, tmp_path):
    open_file = Path.open
    calls = []

    def guard(path, *args, **kwargs):
        assert "smoke_test" not in path.name
        calls.append(path.name)
        return open_file(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    run = Run(Study("algebra"), "smoke")
    for name, seed in run.cells:
        run.task(tmp_path, name, seed)
    assert "smoke_development.json.gz" in calls
    assert "smoke_banks.json.gz" in calls


@pytest.mark.parametrize("name", ("tree_shuffle", "multiply_factors", "small_reverse"))
def test_interrupted_model_and_held_step(tmp_path, name):
    run = Run(Study("algebra"), "smoke")
    seed = 399
    full, partial = tmp_path / "full", tmp_path / "restart"
    uninterrupted = cell(run, full, name, seed)
    assert cell(run, partial, name, seed, stop_at=2)["step"] == 2
    continued = cell(run, partial, name, seed, resume=True)
    assert continued["resumed"]
    for key in ("history_sha256", "optimizer_sha256", "rng_sha256", "initial_sha256"):
        assert continued[key] == uninterrupted[key]
    for label, rec in continued["checkpoints"].items():
        actual = uninterrupted["checkpoints"][label]
        assert rec["weights_sha256"] == actual["weights_sha256"]
    task = run.task(partial, name, seed)
    with pytest.raises(FileExistsError):
        cell(run, partial, name, seed, resume=True)
    file = task.path / "last.pt"
    with pytest.raises(ValueError, match="incompatible"):
        restore(run, file, continued["checkpoints"]["last"]["file_sha256"], name, 400)
    with file.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="hash"):
        inspect(task, continued)


def test_full_smoke_and_incomplete_sweep(tmp_path):
    run = Run(Study("algebra"), "smoke")
    root = tmp_path / "fits"
    sweep(run, root)
    with pytest.raises(ValueError, match="complete"):
        sweep(run, root, resume=True)
    lock = seal(run, root, tmp_path / "sealed")
    assert (lock["fits"], lock["checkpoints"], lock["updates"]) == (17, 44, 102)
    fits = read(tmp_path / "sealed/training.json.gz")
    for f in fits:
        assert f["presentations"] == 96
        if "family" in f["extra"]:
            metrics = f["extra"]["family"]
            assert sorted(row["final_lag"] for row in metrics.values()) == [0, 1, 2]
            assert sum(row["tokens"] for row in metrics.values()) == f["labels"]
    fits[0]["labels"] += 1
    with pytest.raises(ValueError, match="unpaired"):
        run.adapter.audit("smoke", fits, run.plan)
    (root / "small_shuffle-399" / "fit.json").write_text("{}")
    with pytest.raises(ValueError, match="changed completed"):
        seal(run, root, tmp_path / "other")
