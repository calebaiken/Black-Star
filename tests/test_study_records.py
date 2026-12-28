"""Check the committed science records on CPU without requiring private run directories."""

import json
import math
from pathlib import Path
from statistics import mean, stdev

import pytest

from blackstar.benchmarks_v2.functions import VIEWS, partitions
from blackstar.benchmarks_v2.operator import VERSION, configuration
from blackstar.generalization.partition import sha


def record(name):
    return json.loads((Path("results/v05") / (name + ".json")).read_text())


def test_operator_commitments_and_empirical_bands():
    cfg = configuration()
    assert record("operator_freeze") == {
        "config_sha256": sha(cfg),
        "version": VERSION,
        "functions": {key: row.fingerprint() for key, row in partitions(cfg).items()},
    }
    study = record("operators")
    assert study["config"] == cfg
    rank = math.ceil((cfg["calibration"] + 1) * cfg["coverage"])
    for system in cfg["systems"]:
        table = study["systems"][system]
        assert set(table["fits"]) == {f"{m}-{s}" for s in cfg["seeds"] for m in cfg["methods"]}
        for n in cfg["grids"]:
            grid = table["grids"][str(n)]
            assert (
                grid["inputs"]["noisy"]["targets_sha256"]
                == grid["inputs"]["test"]["targets_sha256"]
            )
            assert max(r["max_refinement_change"] for r in grid["inputs"].values()) < 1e-10
            for h in cfg["horizons"]:
                for method in cfg["methods"]:
                    calibration = grid["calibration"][str(h)][method]
                    assert (
                        calibration["rank"] == rank
                        and calibration["count"] == cfg["calibration"]
                    )
                    assert calibration["multiplier"] > 0
                for split in VIEWS:
                    row = grid["results"][split][str(h)]
                    for model in row["models"].values():
                        assert 0 <= model["coverage"] <= model["pointwise_coverage"] <= 1
                        assert (model["coverage"] * cfg["test"]).is_integer()
                        errors = model["scores"]["rmse"]
                        assert len(errors["values"]) == len(cfg["seeds"])
                        assert errors["mean"] == mean(errors["values"])
                    a, b = (
                        row["models"][key]["scores"]["rmse"]["values"]
                        for key in ("fourier", "branch_trunk")
                    )
                    assert row["fourier_minus_branch_trunk_rmse"]["values"] == [
                        x - y for x, y in zip(a, b)
                    ]


def test_pinn_pairing_and_numerical_references():
    study = record("pinn")
    for group in zip(*study["runs"].values(), strict=True):
        assert len({(r["seed"], r["initial_sha256"]) for r in group}) == 1
        for r in group:
            assert len(r["gradient_cosine_per_closure"]) == r["closure_calls"]
    for window, metrics in study["paired"].items():
        for metric, methods in metrics.items():
            for method, item in methods.items():
                values = [r["evaluation"][window][metric] for r in study["runs"][method]]
                assert item["values"] == values and item["sd"] == pytest.approx(stdev(values))
                assert item["difference"]["mean"] == pytest.approx(
                    mean(values) - methods["data"]["mean"]
                )
    data = record("numerical")
    for family in data["fields"]["results"].values():
        assert family[-1]["fd_order"] > 1.9 and family[-1]["spectral_rmse"] < 1e-9
    for name, family in data["quantum"]["results"].items():
        if name == "strang_time_refinement":
            continue
        target = family["grids"][-1]
        assert target["spectral"]["state_rmse"] < 1e-6
        assert target["spectral"]["norm_error"] < 1e-9
        assert target["fd"]["state_rmse"] < family["grids"][-2]["fd"]["state_rmse"]


def test_pilot_coverage_and_refinements():
    pilot = record("pilots")
    cfg = json.loads(Path("configs/pilots.json").read_text())
    assert pilot["config"] == cfg and pilot["config_sha256"] == sha(cfg)
    tau = cfg["lifetime"]["tau_us"]
    data = pilot["lifetime"]
    observed = [x[0] - tau for x in data["runs"]]
    assert len(observed) == cfg["lifetime"]["repeats"]
    assert mean(x[1] <= tau <= x[2] for x in data["runs"]) == data["coverage"]
    assert math.sqrt(mean(v * v for v in observed)) == pytest.approx(data["mle_us"]["rmse"])
    for row in pilot["orbit"]:
        assert [x["rtol"] for x in row["refinement"]] == cfg["orbit"]["rtol"]
        assert row["refinement"][-1]["abs_error_rad"] < 1e-10
    for view in ("clean", "off_grid", "pileup"):
        scores = pilot["waveform"][view]
        assert scores["flags"] / cfg["waveform"]["test"] == scores["flag_rate"]
        assert scores["max_template_error"] < 1e-12


def test_replication_keeps_scientific_times_and_weight_checksums():
    from examples.audit_v05 import compare

    a = [{"seconds": 1, "time": 3, "weights_sha256": "a", "file_sha256": "b"}]
    b = [{**a[0], "seconds": 2, "file_sha256": "different"}]
    report = compare(a, b)
    assert report["equal"]
    assert report["checkpoint_files"] == {"total": 1, "identical": 0}
    assert report["model_weights"] == {"total": 1, "identical": 1}
    for key in ("weights_sha256", "time", "first_second_angle_rms"):
        assert not compare(a, [{**b[0], key: 5}])["equal"]
