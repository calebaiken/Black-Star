"""Fast checks of the first sealed data. No checkpoint loading or fitting."""

import copy

import numpy as np
import pytest

from examples.composition_checks import recount
from examples.regrade_algebra import correct
from examples.regrade_physics import graph
from examples.repeat_composition import RESULTS, compare, read
from examples.review_composition import verify


@pytest.mark.parametrize(
    "study", ("algebra", "physics", "manifold", "proof", "locality", "restoring")
)
@pytest.mark.parametrize("stage", ("pilot", "confirm"))
def test_paired_scientific_records(study, stage):
    verify(study, stage)


def test_crossed_level_uncertainty_requires_all_signed_cells():
    root = RESULTS / "algebra/confirm/evaluation"
    arms = read(root / "primary.json.gz")["A7"]
    data = read(root / "analysis.json")
    summary = copy.deepcopy(data["primary"]["A7"])
    plan = {"seed": 430781, "draws": 4000}
    summary["interval"][1] += 0.1
    with pytest.raises(ValueError, match="interval"):
        recount("A7", summary, data["seeds"], plan, arms)


def test_same_source_digests():
    path = RESULTS / "algebra/pilot"
    record = compare(path, path)
    assert record["identical_checkpoint_files"] == record["identical_weight_digests"] == 132


def test_independent_unisolvent_checks_reject_unsupported_and_sample_collisions():
    ref = ((1, "3"),)
    assert correct("(x+x)+x", "x", ref)
    assert not correct("3*x+x*(x-1)*(x-2)", "x", ref)
    for unsupported in ("3*y", "3*x+0/x", "3*x+f(1)", "x.__class__", "(x**99)**99"):
        assert not correct(unsupported, "x", ref)


def test_reference_pair_energy_sign_mass_and_coordinate_order():
    # Unit separation springs, moving from 1 to 2, w=.5, alpha=1, unequal masses.
    y = np.array(
        [[[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0]]]
    )
    record = {
        "q": [[0, 0], [10000, 0]],
        "p": [[0, 0], [0, 0]],
        "mass": [10000, 20000],
        "edges": [[0, 1, 5000]],
        "alpha2": 2,
        "law": "algebraic",
    }
    row = graph(y, y, [record])
    assert row["angular_momentum_drift"][0] == 4
    assert row["momentum_drift"][0] == 2
    assert row["true_energy_drift"][0] == pytest.approx(1 + 0.5 * (0.3 + 0.4 * np.log(5 / 2)))


def test_published_index_covers_all_replays_and_seed_contrasts(tmp_path):
    from examples.summarize_composition import write

    new = tmp_path / "summary"
    write(new)
    old = RESULTS / "overview"
    for name in ("summary.json", "contrasts.csv", "resources.csv"):
        assert (new / name).read_text(encoding="utf-8") == (old / name).read_text(
            encoding="utf-8"
        )
    index = read(old / "summary.json")
    assert len(index["primary_ids"]) == 34
    costs = index["totals"]
    assert costs["fits"] == 408
    assert costs["updates"] == 139_200
    assert costs["presentations"] == 139_200 * 16
    assert costs["restarted_fits"] == 102
    assert costs["identical_weight_digests"] == costs["checkpoints"] == 1061
    assert costs["identical_paths"] == 960
    with pytest.raises(FileExistsError):
        write(new)


def test_study_index_matches_seals_and_project_state():
    from pathlib import Path

    from examples.repeat_composition import digest

    state = read(Path("PROJECT_STATE.json"))
    entry = state["experiments"]["composition-1"]
    summary = read(Path(entry["totals"]))
    baseline = read(Path(entry["baseline"]))
    assert entry["base"] == baseline["baseline_sha"]
    assert baseline["base"] == "research/geometric-reasoning"
    assert (
        baseline["heads"].items()
        <= {
            **state["branches"],
            "main": state["branches"]["main_at_audit"],
        }.items()
    )
    for key, value in summary["totals"].items():
        if key in entry:
            assert entry[key] == value
    comparisons = []
    for study, info in entry["studies"].items():
        design = read(RESULTS / study / "design/index.json")
        assert info["design_sha256"] == digest(design)
        config = read(Path(info["config"]))
        assert digest(config) == design["config_sha256"]
        for stage, records in info["stages"].items():
            assert records["seeds"] == config["stages"][stage]["seeds"]
            scores = read(Path(records["scores"]))
            assert set(info["primary"]) == scores["primary"].keys()
            assert scores["seeds"] == records["seeds"]
            if study == "manifold":
                assert records["paths"] == scores["paths"]
            else:
                lock = read(Path(records["lock"]))
                assert all(records[k] == lock[k] for k in ("fits", "updates", "checkpoints"))
        comparisons.extend(info["primary"])
    assert comparisons == summary["primary_ids"]
    assert entry["primary_comparisons"] == len(comparisons)
