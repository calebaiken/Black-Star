"""Cross-check the public geometry record without training or loading private weights."""

import csv
import math
import statistics
from fractions import Fraction
from pathlib import Path

import pytest

from blackstar.generalization.partition import sha
from blackstar.geometry.analysis import PRIMARY
from blackstar.geometry.lock import check_pairs, cpu_budgets, sealed
from blackstar.geometry.records import RECORDS, configuration, read
from examples.check_geometry_paths import recount_bootstrap
from examples.review_geometry import recount


def rows(directory, name):
    with (directory / f"{name}.csv").open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


@pytest.fixture(scope="module", params=["pilot", "confirm"])
def study(request):
    stage = request.param
    folder = RECORDS / stage
    name, training = sealed(folder)
    assert name == stage
    report = read(folder / "evaluation" / "analysis.json")
    scores = read(folder / "evaluation" / "trajectories.json.gz")
    return stage, folder, training, report, scores


def test_study_lock_and_reference_audits(study):
    stage, folder, training, report, scores = study
    cfg = configuration()
    seeds = cfg["study"][stage]["seeds"]
    assert check_pairs(training) == len(seeds) * 6
    assert len(training) == 35 * len(seeds)
    lock = read(folder / "lock.json")
    assert lock["updates"] == len(training) * 300
    assert lock["worker_peak_bytes"] < 2 * 1024**3
    assert not lock["finished"]["skipped"]
    assert report["scores_sha256"] == sha(scores)
    assert set(report["primary"]) == set(PRIMARY)
    assert report["manifest"]["lock_sha256"] == sha(lock)
    assert set(scores) == set(cfg["oscillator"]["systems"]) | {"graph"}
    assert (
        max(v for group in report["manifest"]["development"].values() for v in group.values())
        <= 1e-7
    )
    assert recount_bootstrap(stage, scores, report, seeds) < 1e-11
    recount(stage, cfg)
    if stage == "pilot":
        assert read(folder / "budget.json") == cpu_budgets(cfg, training)


def test_committed_mechanical_evidence(study):
    _stage, folder, training, _report, scores = study
    references = read(folder / "evaluation" / "reference.json")
    for system, panels in references.items():
        assert panels == scores[system]["checks"]
        for ref in panels.values():
            for result in ref.values() if system == "graph" else [ref]:
                assert result["tightening_max"] <= 1e-7
                if system != "graph":
                    assert result["analytic_max"] <= 1e-7
                method = "verlet" if system == "graph" else "rk4"
                errors = result["max_coordinate_errors"]
                assert errors[method + "_half"] < errors[method]
    for method, records in scores["graph"]["symmetry"].items():
        for actions in records.values():
            assert set(actions) == {
                "rotation",
                "translation",
                "reflection",
                "permutation",
                "combined",
            }
            for action, table in actions.items():
                assert len(table["force_absolute"]) == 42
                if method in ("potential", "equivariant", "pairwise") or (
                    method == "message" and action == "permutation"
                ):
                    assert max(table["force_normalized"]) < 1e-10
                    assert max(table["map_normalized"]) < 1e-10
    for system, items in scores.items():
        for method, replicates in items["models"].items():
            for seed, snapshots in replicates.items():
                cell = training[f"{system}_{method}-{seed}"]
                assert snapshots.keys() == cell["meta"]["task"]["snapshots"].keys()
                for name, panels in snapshots.items():
                    for split, metrics in panels.items():
                        assert split == "ood" or name == "last"
                        assert len(metrics["state_rmse"]) == (40 if system == "graph" else 96)
                        assert all(
                            v is not None and math.isfinite(v) for v in metrics["state_nrmse"]
                        )
                        if system in ("driven", "damped"):
                            assert {"symplectic_defect", "reversibility_rmse"}.isdisjoint(
                                metrics
                            )
                            assert "work_balance_mae" in metrics
                        else:
                            assert "work_balance_mae" not in metrics
                            if method in (
                                "symplectic",
                                "symplectic_phase",
                                "action",
                                "action_phase",
                                "potential",
                                "pairwise",
                            ):
                                assert max(metrics["symplectic_defect"]) < 1e-10
                        if system != "graph":
                            for r, a, rmse in zip(
                                metrics["radial_mse"],
                                metrics["angular_mse"],
                                metrics["state_rmse"],
                                strict=True,
                            ):
                                assert r + a == pytest.approx(rmse**2, rel=1e-10, abs=1e-12)


def test_paired_estimate_export(study):
    stage, folder, _training, _report, _scores = study
    data = folder / "evaluation"
    means = {
        (v["system"], v["split"], v["method"], v["snapshot"], v["metric"]): v
        for v in rows(data, "estimates")
    }
    seeds = configuration()["study"][stage]["seeds"]
    for row in rows(data, "contrasts"):
        s, split, contrast, tag, k = (
            row[key] for key in ("system", "split", "contrast", "snapshot", "metric")
        )
        a, b = contrast.split("-")
        first = means[s, split, a, tag, k]
        second = means[s, split, b, tag, k]
        if row["resolved_groups"] != row["total_groups"]:
            assert not row["lower"] and not row["upper"]
            continue
        for column in ["mean", *(f"seed_{seed}" for seed in seeds)]:
            assert float(first[column]) - float(second[column]) == pytest.approx(
                float(row[column]), abs=1e-11, rel=1e-9
            )
        assert float(row["lower"]) <= float(row["upper"])


def test_review_and_replay(study):
    stage, folder, training, _report, scores = study
    repeat = read(folder / "replay.json")
    lock = read(folder / "lock.json")
    assert repeat["first_lock_sha256"] == sha(lock)
    assert len(repeat["restarted_cells"]) == 35
    assert repeat["fits"] == len(training)
    assert repeat["checkpoints"] == lock["checkpoints"]
    assert not any(repeat["semantic_mismatches"].values())
    assert all(row["scores_and_trajectory_digests"] for row in repeat["systems"].values())
    checked = read(folder / "path_check.json")
    assert checked["stage"] == stage
    assert checked["interval_max"] < 1e-11
    assert set(checked["systems"]) == set(scores)


def test_index_and_scope():
    data = read(Path("PROJECT_STATE.json"))
    study = data["experiments"]["geometry-1"]
    baseline = read(RECORDS / "baseline.json")
    assert study["base"] == baseline["baseline_sha"]
    assert study["config_sha256"] == sha(configuration())
    assert study["neural_fits"] == 280 and study["optimizer_updates"] == 84000
    assert read(RECORDS / "fixtures.json")["verification"]["outcome"] == "VERIFIED"
    for stage in ("pilot", "confirm"):
        info = study["stages"][stage]
        assert info["lock_sha256"] == sha(read(RECORDS / stage / "lock.json"))
        report = read(RECORDS / stage / "evaluation" / "analysis.json")
        assert info["scores_sha256"] == report["scores_sha256"]
        assert info["paired_means"] == {
            k: r["ood"]["last"]["mean"] for k, r in report["primary"].items()
        }


def test_action_speed_diagnostic_matches_each_archived_phase(study):
    stage, folder, _training, _report, scores = study
    diagnostic = read(folder / "action_speed.json")
    assert diagnostic["stage"] == stage
    assert set(diagnostic["results"]) == {"action", "action_phase"}
    for method, arms in diagnostic["results"].items():
        original = scores["harmonic"]["models"][method]
        assert arms.keys() == original.keys()
        for seed, splits in arms.items():
            for split, values in splits.items():
                drift = original[seed]["last"][split]["phase_drift"]
                expected = [19.2 * (omega - 1) for omega in values["omega"] for _ in range(4)]
                assert drift == pytest.approx(expected, abs=1e-12)
                assert values["slower_than_true"] == sum(v < 1 for v in values["omega"])


def test_selected_duffing_controls_match_archives(study):
    stage, folder, training, _report, scores = study
    diagnostic = read(folder / "duffing_escape.json")
    assert diagnostic["stage"] == stage and diagnostic["split"] == "ood"
    assert set(diagnostic["results"]) == {"symplectic", "symplectic_phase"}
    for method, row in diagnostic["results"].items():
        natural = scores["duffing"]["models"][method]
        assert row["seeds"].keys() == natural.keys()
        for seed, paths in natural.items():
            e = paths["last"]["ood"]["true_energy_drift"]
            reported = row["seeds"][seed]["1"]
            assert reported["mean_true_drift"] == pytest.approx(statistics.mean(e))
            assert reported["median_true_drift"] == pytest.approx(statistics.median(e))
        case = row["selected"]
        chosen = training[f"duffing_{method}-{case['seed']}"]
        assert case["checkpoint_sha256"] == chosen["checkpoints"]["last"]["file_sha256"]
        q, p = map(Fraction, case["initial"])
        assert (
            (p * p + q * q) / 2 + q**4 / 4
            == Fraction(case["true_energy_fraction"])
            < Fraction(10611, 2500)
        )
        certificate = case["continuous_learned"]
        assert certificate["outcome"] == "VERIFIED"
        assert certificate["evidence"][0]["measurements"]["kinetic_lower"] > 0.5
        gaps = case["discrete_max_gaps_to_adaptive"]
        assert case["adaptive_tightening"] < gaps["4"] < gaps["2"] < gaps["1"]
