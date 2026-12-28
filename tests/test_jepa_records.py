"""Public measurements and the extra polar diagnostic. No training or private state."""

from collections import defaultdict
from math import isclose

import numpy as np
import pytest

from examples.composition_checks import table
from examples.jepa_atlas import ARMS, ROOT, principal
from examples.jepa_error_budget import partition
from examples.jepa_tables import render
from examples.repeat_composition import read


def test_registered_results_are_complete_and_unselected():
    assert render() == (ROOT / "CONFIRMATION.md").read_text(encoding="utf8")
    summary = read(ROOT / "overview/summary.json")
    data = table(ROOT / "overview/contrasts.csv")
    assert len(data) == summary["comparisons"] == 151
    confirm = {r["id"]: r for r in data if r["stage"] == "confirm"}
    assert sorted(confirm) == sorted(summary["confirm_ids"])
    assert len(confirm) == 80
    assert {k for k, r in confirm.items() if r["status"] != "complete"} == {
        "H2.absolute_drift.base.last"
    }
    winding = confirm["H2.absolute_drift.base.last"]
    assert winding["unavailable_pairs"] == "29" and not winding["mean"] and not winding["lower"]
    for r in confirm.values():
        higher = r["direction"] == "higher"
        supported = r["status"] == "complete" and (
            float(r["lower"]) > 0 if higher else float(r["upper"]) < 0
        )
        assert r["favorable_interval"] == str(supported)
    # Preservation of invariants and successful operation transfer are distinct questions.
    assert float(confirm["H1.absolute_drift.base.last"]["lower"]) > 0
    assert float(confirm["H3.true_energy_drift.base.last"]["first_mean"]) < 1e-12
    assert float(confirm["H3.absolute_drift.base.last"]["first_mean"]) > 10
    for key, rate in (("X1", 0), ("X2", 1)):
        for metric in ("joint", "verified"):
            d = confirm[f"{key}.{metric}.base.last"]
            assert float(d["first_mean"]) == float(d["second_mean"]) == rate


def test_paired_training_digests_and_overhead():
    overview = ROOT / "overview"
    report = read(overview / "summary.json")
    fits = table(overview / "fits.csv")
    groups = defaultdict(dict)
    assert len(fits) == report["fits"] == 558
    assert sum(int(f["presentations"]) for f in fits) == report["presentations"] == 2678400
    for f in fits:
        groups[f["stage"], f["system"], f["seed"]][f["arm"]] = f
        if f["arm"] in ("base", "detached"):
            assert f["defined_cosines"] == "0" and not f["mean_cosine"]
        else:
            assert f["defined_cosines"] == "31"
            assert -1 <= float(f["mean_cosine"]) <= 1
        assert int(f["peak_bytes"]) < 3 * 1024**3
    assert len(groups) == 9 * (3 + 5)
    for (stage, _, _), rows in groups.items():
        assert set(rows) == set(ARMS) | ({"light", "heavy"} if stage == "pilot" else set())
        for key in ("backbone_start", "order_sha256", "presentations", "labels", "deployed"):
            assert len({r[key] for r in rows.values()}) == 1
        assert rows["base"]["backbone_final"] == rows["detached"]["backbone_final"]
        assert rows["base"]["extra_trainable"] == "0"
        assert int(rows["joint"]["extra_trainable"]) > 0
        assert len({r["trainable"] for a, r in rows.items() if a != "base"}) == 1
    for row in table(overview / "overhead.csv"):
        assert 0 < float(row["lower"]) <= float(row["upper"])


def test_polar_allocation_covers_reversal_shrinkage_and_vanishing_radius():
    reference = np.array([[[1.0, 0.0], [1.0, 0.0]]] * 5)
    path = reference.copy()
    path[:, 1] = [[1, 0], [-1, 0], [0, 0], [0, 2], [0.5, 0]]
    scores = partition(path, reference)
    np.testing.assert_allclose(scores["nrmse"], [0, 2, 1, np.sqrt(5), 0.5])
    np.testing.assert_allclose(scores["radial_nmse"], [0, 0, 1, 1, 0.25])
    np.testing.assert_allclose(scores["direction_nmse"], [0, 4, 0, 4, 0])
    np.testing.assert_allclose(
        scores["radial_part"] + scores["direction_part"], scores["nrmse"]
    )
    rotation = np.array([[0, 1], [-1, 0]])
    for k, v in partition(path @ rotation, reference @ rotation).items():
        np.testing.assert_allclose(v, scores[k])
    with pytest.raises(ValueError):
        partition(path[:, :1], reference[:, :1])
    with pytest.raises(ValueError):
        partition(0 * path, 0 * reference)
    row = np.array([[[1.0, 0.0], [1.0, 0.0], [0.0, 0.0]]])
    with pytest.raises(ValueError):
        partition(row, row)


def test_polar_records_match_original_paths_and_have_all_arms():
    records = table(ROOT / "polar_exploratory.csv")
    assert len(records) == 6 * 5 * 7
    for name in ("harmonic", "transfer"):
        published = ROOT / name / "confirm" / "evaluation"
        hashes = read(published / "inference.json")
        fields = {
            (r["system"], r["arm"], r["seed"], r["panel"]): r
            for r in table(published / "per_seed.csv")
            if r["budget"] == "last"
        }
        matched = set()
        for r in records:
            key = tuple(r[k] for k in ("system", "arm", "seed", "panel"))
            if key not in fields:
                continue
            assert key not in matched
            matched.add(key)
            assert hashes["-".join(key[:3])]["outputs_sha256"] == r["outputs_sha256"]
            total = float(r["direction_part"]) + float(r["radial_part"])
            assert isclose(total, float(fields[key]["state_nrmse"]), abs_tol=1e-12)
            assert isclose(total, float(r["nrmse"]), abs_tol=1e-12)
        assert len(matched) == 3 * 5 * 7


def test_plot_handles_constant_embedding_and_keeps_pairwise_geometry():
    data = np.array([[1.0, 2.0], [3.0, 4.0], [1.0, 6.0]])
    flat = principal(np.ones_like(data))
    assert flat["explained"] == [0, 0]
    np.testing.assert_array_equal(flat["xy"], np.zeros_like(data))
    result = principal(data)
    assert sum(result["explained"]) == pytest.approx(1)

    def distances(x):
        return np.linalg.norm(x[:, None] - x[None, :], axis=2)

    np.testing.assert_allclose(distances(np.array(result["xy"])), distances(data), atol=1e-6)


@pytest.mark.parametrize("system", ["damped", "driven"])
def test_open_orbit_distinct_radii_can_still_share_a_trajectory(system):
    from examples.audit_jepa_groups import orbit_coordinate

    def solution(t):
        if system == "damped":
            w = np.sqrt(0.99)
            return np.exp(-0.1 * t) * np.array(
                [np.cos(w * t), -0.1 * np.cos(w * t) - w * np.sin(w * t)]
            )
        return np.array([np.cos(t) - 0.1 * np.cos(2 * t), -np.sin(t) + 0.2 * np.sin(2 * t)])

    x, y = solution(0.7), solution(2.3)
    assert abs(np.linalg.norm(x) - np.linalg.norm(y)) > 0.01
    label = orbit_coordinate(system, *x, 0.7)
    assert label == pytest.approx(orbit_coordinate(system, *y, 2.3), abs=1e-12)
    assert abs(label - orbit_coordinate(system, 2 * y[0], 2 * y[1], 2.3)) > 0.01
