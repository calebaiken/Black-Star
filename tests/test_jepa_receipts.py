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


def test_corrected_wheel_retains_first_archive_failures_and_jepa_replay():
    state = read(Path("PROJECT_STATE.json"))["experiments"]["jepa-1"]
    package = state["packaging"]
    checks = read(Path(package["record"]))
    original = read(Path(state["repeat"]["record"]))
    first = checks["first_combined_check"]
    assert first["wheel_sha256"] == original["wheel_sha256"] != checks["wheel"]["sha256"]
    assert first["checkout"] == {"passed": 906, "tests": 906, "failed": []}
    extracted = first["installed_wheel_with_source_zip"]
    assert extracted["tests"] == 906 and extracted["passed"] == 904
    assert set(extracted["failed"]) == {
        "tests/test_academy_ii_analysis.py::test_prediction_and_checkpoint_guards",
        "tests/test_academy_ii_analysis.py::test_eval_stops_before_unblinding_on_mismatched_artifact",
    }
    assert package["wheel_sha256"] == checks["wheel"]["sha256"]
    assert (
        package["source_commit"]
        == checks["wheel"]["source_commit"]
        == checks["fix"]["source_commit"]
    )
    metadata = checks["replay"]
    assert metadata["record"] == package["wheel_replay"]
    repeat = read(Path(package["wheel_replay"]))
    assert repeat["strict"] is True
    assert repeat["studies"] == read(ROOT / "wheel_replay.json")["studies"]
    assert (
        metadata["numerically_matching_prediction_jobs"]
        == original["same_stack"]["predictions"]
    )
    assert (
        metadata["byte_identical_ordinary_weights"]
        == original["deployments"]["ordinary_models"]
    )
    assert metadata["matched_head_free_panels"] == original["deployments"]["verified_panels"]


def test_pr6_fits_and_geodesics_still_agree_after_integration():
    state = read(Path("PROJECT_STATE.json"))["experiments"]["jepa-1"]
    package = state["packaging"]
    checks = read(Path(package["record"]))["backward"]
    assert checks["record"] == package["backward_replay"]
    assert checks["same_baseline_recount"] is True
    before = read(Path(checks["original_record"]))
    after = read(Path(checks["record"]))
    assert before.keys() == after.keys()
    assert before["manifold"] == after["manifold"]
    totals = {
        "identical_fits_excluding_resources_resume_and_file_encoding": 0,
        "updates": 0,
        "identical_weight_digests": 0,
        "restarted_fits": 0,
    }
    for name, stages in before.items():
        assert stages.keys() == after[name].keys() == {"pilot", "confirm"}
        if name == "manifold":
            continue
        for stage, prior in stages.items():
            now = after[name][stage]
            assert now.keys() == prior.keys()
            # Rerun timing, archive bytes and the hashes covering those may differ.
            for key in now:
                if not key.startswith("repeat_") and key != "identical_checkpoint_files":
                    assert now[key] == prior[key]
            for key in totals:
                totals[key] += now[key]
    assert totals == {
        "identical_fits_excluding_resources_resume_and_file_encoding": state[
            "historical_counts"
        ]["pr6_fits"],
        "updates": state["historical_counts"]["pr6_updates"],
        "identical_weight_digests": state["historical_counts"]["pr6_matching_weight_digests"],
        "restarted_fits": 102,
    }
