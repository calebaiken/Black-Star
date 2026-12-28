import math

import pytest
import torch

from blackstar.composition.manifold import ROOT, evaluate, read, reference, roll, sha


def test_smoke_no_training_and_no_overwrite(tmp_path):
    archive = tmp_path / "paths.json.gz"
    summary = evaluate("smoke", tmp_path / "out", archive=archive)
    assert summary["within_limit"] and summary["paths"] == 20
    assert summary["primary"]["C1"]["mean"] < 0
    assert summary["primary"]["C2"]["mean"] < 0
    assert summary["paths_sha256"] == sha(read(archive))
    with pytest.raises(FileExistsError):
        evaluate("smoke", tmp_path / "out")


def test_failed_reference_reconstruction_and_refinement():
    d = read(ROOT / "design/pilot.json.gz")
    first = read(ROOT / "refinement.json")
    assert d["inputs"][0]["key"] == first["key"]
    assert first["original"]["change"] > first["target_max"]
    actual = reference(d["inputs"][0]["source"], 64, 3, 1e-9)
    assert actual["gap"] < 1e-9 and actual["change"] < 1e-9
    # Cross-platform changes in last-place values are allowed.
    assert actual["change"] < first["original"]["change"] / 10


@pytest.mark.parametrize("d", [1, 2])
@pytest.mark.parametrize("horizon", [0.0, 0.4, 3.8])
def test_geodesic_methods_and_supplied_speed(d, horizon):
    start = {
        "x": [1.0, 0.0, 0.0][: d + 1],
        "v": [0.0, 1.0, 0.0][: d + 1],
        "radius": 1.0,
        "dimension": d,
    }
    if horizon == 0:
        start["v"] = [0.0] * (d + 1)
        horizon = 1.0
        assert reference(start, 32, horizon, 1e-10)["gap"] == 0.0
    for method in ("ambient", "project", "speed", "intrinsic", "atlas_rk4"):
        path, switches = roll(start, 32, horizon, method)
        assert torch.isfinite(path).all()
        pos, v = path[-1].chunk(2)
        if not start["v"][1]:
            torch.testing.assert_close(path[-1], path[0])
        elif method == "ambient":
            assert pos.norm().item() == pytest.approx(math.hypot(1, horizon))
        elif method == "project":
            assert v.norm().item() == pytest.approx((1 + horizon**2 / 32) ** (-0.5))
        else:
            assert v.norm().item() == pytest.approx(1.0)
            a = 32 * math.atan(horizon / 32) if method == "speed" else horizon
            assert pos[0].item() == pytest.approx(math.cos(a), abs=2e-11)
            if horizon > math.pi and method == "atlas_rk4":
                assert switches >= 1


def test_stationary_metric_has_no_speed_ratio_and_requires_the_right_sphere():
    from blackstar.composition.manifold import metrics

    stationary = {"x": [0, 1], "v": [0, 0], "dimension": 1, "radius": 1}
    state, _ = roll(stationary, 4, 1.0, "intrinsic")
    result = metrics(state, state, 1, "intrinsic")
    assert result["speed_ratio"] is None
    assert result["nrmse"] == result["energy_drift"] == 0
    for change in ({"radius": 2}, {"v": [0, 0.5]}, {"x": [0, math.nan]}, {"dimension": 2}):
        with pytest.raises(ValueError, match="tangent"):
            reference({**stationary, **change}, 4, 1.0, 1e-9)
    with pytest.raises(ValueError, match="horizon"):
        reference(stationary, 0, 1.0, 1e-9)
    with pytest.raises(ValueError, match="tolerances"):
        reference(stationary, 4, 1.0, 1e-9, rtols=(1e-11,))
    with pytest.raises(ValueError, match="tangent"):
        reference({**stationary, "v": [1e6, 0]}, 4, 1.0, 1e-9)
    with pytest.raises(ValueError, match="path"):
        metrics(state, state[1:], 1, "intrinsic")
    with pytest.raises(ValueError, match="path"):
        metrics(state, state * math.nan, 1, "intrinsic")
