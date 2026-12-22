"""Every registered condition, one smoke seed, no scientific fitting or evaluation."""

import random

import pytest
import torch

from blackstar.autonomy.design import STUDIES, Run, Study
from blackstar.autonomy.order import ARMS, OrderRun, observe
from blackstar.autonomy.run import Predictions, compare, execute, seal_fits
from blackstar.autonomy.search_score import replay_proofs
from blackstar.composition.score import Locked
from blackstar.generalization.partition import sha
from blackstar.geometry.records import read


@pytest.fixture(autouse=True)
def restore_settings():
    before = (
        random.getstate(),
        torch.get_num_threads(),
        torch.are_deterministic_algorithms_enabled(),
    )
    try:
        with torch.random.fork_rng(devices=[]):
            yield
    finally:
        random.setstate(before[0])
        torch.set_num_threads(before[1])
        torch.use_deterministic_algorithms(before[2])


@pytest.mark.parametrize("name", STUDIES)
def test_all_conditions_use_the_cpu_loop(tmp_path, name, monkeypatch):
    study = Study(name, tmp_path / name)
    original = Study.data
    path = study.root / "smoke"
    roles = []

    def guarded(self, stage, role):
        assert stage == "smoke"
        if role == "test":
            assert (path / "lock/lock.json").exists()
        if role == "reference":
            assert (path / "predictions/complete.json").exists()
        roles.append(role)
        return original(self, stage, role)

    monkeypatch.setattr(Study, "data", guarded)
    sealed = execute(study, action="fit", exercise=True)
    assert set(roles) == {"development", "banks"}
    run = Run(study, "smoke")
    assert sealed["fits"] == len(run.cells)
    assert sealed["updates"] == len(run.cells) * run.plan["stages"]["smoke"]["steps"]
    fits = read(path / "lock/training.json.gz")
    assert all(r["resumed"] and r["rng_sha256"] and r["optimizer_sha256"] for r in fits)
    result = execute(study, action="grade")
    assert "test" in roles and "reference" in roles
    assert result["lock_sha256"] == sha(sealed)
    assert result["rows"] >= result["group_cells"] > 0
    assert result["effects"] > 0
    assert set(read(path / "review/inference.json.gz")) == set(Predictions(run).jobs_by_name)
    assert execute(study, resume=True) == result
    with pytest.raises(FileExistsError):
        execute(study)
    if name == "programs":
        assert result["diagnostics"] == {"disagreements": 0, "incorrect_scope": 0}
        # Exercise the developer-only curriculum without consulting the scientific pilot.
        order = OrderRun(study, "smoke")
        root = path / "order"
        seal_fits(order, root, False, True)
        locked = Locked(order, root / "training", root / "lock")
        validation = list(observe(locked, fits))
        assert len(validation) == len(run.development["validation"]) * len(ARMS)
        assert {r["arm"] for r in validation} == set(ARMS)
    if name == "search":
        replay = replay_proofs(path / "review/proofs.json.gz")
        assert replay["verified_unique_proofs"] == result["diagnostics"]["unique_proofs"]


def test_uninterrupted_and_restarted_match_and_reject_corrupt_checkpoints(tmp_path):
    first, second = [Study("signals", tmp_path / k) for k in ("first", "second")]
    execute(first, exercise=True)
    execute(second)
    a, b = first.root / "smoke", second.root / "smoke"
    report = compare(a, b)
    assert report["restarted"] == 0 and report["fits"] == len(Run(first, "smoke").cells)
    checkpoint = next((a / "training").glob("*/last.pt"))
    checkpoint.write_bytes(b"incomplete")
    with pytest.raises(ValueError, match="checkpoint drift"):
        Locked(Run(first, "smoke"), a / "training", a / "lock")
