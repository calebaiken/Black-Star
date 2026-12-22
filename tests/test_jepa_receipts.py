"""Compare replays without confusing scientific agreement with identical container files."""

import copy
import hashlib
from pathlib import Path

import pytest
import torch

from examples.audit_jepa_replay import check_state
from examples.repeat_composition import read
from examples.review_jepa import ROOT


def test_checkpoint_audit_excludes_only_recorded_timing():
    state = {
        "log": {
            "step": 1,
            "seconds": 1.0,
            "tokens_per_second": 2.0,
            "update_ns": [3],
            "history": [{"lr": 0.01, "seconds": 5.0}],
        },
        "model": {"p": torch.tensor([0.0, 1.0])},
        "optimizer": {"scalar": torch.tensor(1.0)},
        "rng": (0, torch.ones(3, dtype=torch.uint8)),
    }
    other = copy.deepcopy(state)
    other["log"].update(seconds=2.0, tokens_per_second=1.0, update_ns=[4])
    assert check_state(state, other, True) == ["seconds", "tokens_per_second", "update_ns"]
    assert state["log"]["seconds"] == 1
    with pytest.raises(ValueError):
        check_state(state, other, False)
    other["log"]["history"][0]["seconds"] = 2.0
    with pytest.raises(ValueError, match="history"):
        check_state(state, other, True)
    for key in ("model", "optimizer", "rng", "length"):
        mutated = copy.deepcopy(state)
        if key == "model":
            mutated[key]["p"][0] = -0.0  # equality by value would miss the sign bit
        elif key == "optimizer":
            mutated[key]["scalar"] = torch.tensor(1.0, dtype=torch.float64)
        elif key == "rng":
            mutated[key][1][0] = 0
        else:
            mutated["log"]["update_ns"].append(3)
        with pytest.raises(ValueError):
            check_state(state, mutated, True)


def test_installed_replay_scoped_to_all_stages():
    validation = read(ROOT / "validation.json")
    record = read(ROOT / "wheel_replay.json")
    decoded = read(ROOT / "decoded_state.json")
    assert record["strict"] is True
    assert validation["version"] == read(Path("PROJECT_STATE.json"))["version"]
    assert validation["windows_executed"] is False
    assert record["studies"].keys() == decoded["studies"].keys()
    assert len(record["studies"]) == 6
    assert set(decoded["excluded_from_last_log"]) == {
        "seconds",
        "tokens_per_second",
        "update_ns",
    }
    for name, r in record["studies"].items():
        root = ROOT / name
        lock = read(root / "lock.json")
        scores = read(root / "evaluation/analysis.json")
        hashes = read(root / "evaluation/inference.json")
        check = decoded["studies"][name]
        assert r["fits"] == lock["fits"] == check["timers_differ"]
        assert r["weight_digests"] == lock["checkpoints"] == check["checked"]
        assert r["updates"] == lock["updates"]
        assert r["effects"] == len(scores["effects"])
        assert r["predictions"] == len(hashes)
        assert r["outputs_sha256"] == scores["outputs_sha256"]
        assert r["observation_sha256"] == scores["observation_sha256"]
        assert r["identical_files"] == check["identical_bytes"]
        assert check["checked"] == sum(
            check.get(k, 0)
            for k in ("identical_bytes", "timers_differ", "same_decoded_values_different_bytes")
        )
    for key in (
        "fits",
        "updates",
        "effects",
        "predictions",
        "identical_files",
        "weight_digests",
        "interrupted_or_resumed",
    ):
        assert sum(r[key] for r in record["studies"].values()) == validation["same_stack"][key]
    for path in (ROOT / "figures").glob("*.svg"):
        assert (
            hashlib.sha256(path.read_bytes()).hexdigest()
            == validation["first_and_strict_figure_sha256"][path.name]
        )


def test_deployment_manifests_commit_only_confirmed_backbones():
    from blackstar.generalization.partition import sha

    entries = read(ROOT / "deployment.json")
    ordinary = read(ROOT / "plain_inference.json")
    assert ordinary.keys() == entries.keys()
    count = panels = 0
    assert set(entries) == {"harmonic", "transfer", "trees"}
    for name, archive in entries.items():
        scores = read(ROOT / name / "confirm/evaluation/analysis.json")
        assert ordinary[name] == {
            "models": len(archive),
            "matched_panels": sum(r["panels"] for r in archive.values()),
            "trusted_manifest_sha256": sha(archive),
            "confirmed_inputs_sha256": scores["inputs_sha256"],
        }
        fits = read(ROOT / name / "confirm/training.json.gz")
        selected = {f"{r['name']}-{r['seed']}": r for r in fits if r["name"].endswith("-joint")}
        assert selected.keys() == archive.keys()
        for job, r in selected.items():
            out = archive[job]
            assert out["source_file_sha256"] == r["checkpoints"]["last"]["file_sha256"]
            assert out["model_sha256"] == r["backbone_final"]
            assert 0 < out["parameters"] < r["parameters"]
            count += 1
            panels += out["panels"]
    assert (count, panels) == (45, 135)
