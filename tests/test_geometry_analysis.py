"""Sampling units, unresolved values and score integrity, independent of trial outcomes."""

import numpy as np
import pytest
import torch

from blackstar.geometry.analysis import (
    PRIMARY,
    compare,
    group_values,
    summarize,
    weights,
)
from blackstar.geometry.records import configuration, publish
from blackstar.geometry.score import collect
from blackstar.geometry.tasks import conditions


def test_crossed_draws_agree_with_direct_indexing():
    # Each seed sees the same group sample. All transformations stay with their parents.
    z = np.array([[3, 10, 1, 4, -6], [12, 4, -1, 8, 1], [0, 9, 0, 7, 4]], dtype=float)
    draws = 257
    seed = 625
    w = weights(3, [2, 2, 3, 3, 3], draws, seed)
    rng = np.random.default_rng(seed)
    rows = rng.integers(3, size=(draws, 3))
    two = rng.integers(2, size=(draws, 2))
    three = rng.integers(3, size=(draws, 3)) + 2
    direct = [
        np.mean([z[i, j] for i in selected for j in list(left) + list(right)])
        for selected, left, right in zip(rows, two, three, strict=True)
    ]
    np.testing.assert_allclose(w @ z.ravel(), direct, atol=1e-13)
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(w.reshape(draws, 3, 5)[:, :, :2].sum((1, 2)), 2 / 5)
    result = summarize(z, w)
    assert result["values"] == pytest.approx(z.mean(1))
    assert result["mean"] == pytest.approx(z.mean())
    assert result["sd"] == pytest.approx(z.mean(1).std(ddof=1))
    assert result["interval"] == pytest.approx(np.percentile(direct, [2.5, 97.5]))


def test_missing_phase_never_becomes_a_zero_hit():
    rows = [[1.0, 3.0, 2.0, 4.0, 5.0, 5.0, None, 7.0], [0.0] * 8]
    z = group_values(rows, {"views": 4, "strata": [0, 0]})
    assert np.isnan(z[0, 1]) and z[0, 0] == 2.5
    result = summarize(z, weights(2, [0, 0], 20, 3))
    assert result["resolved"] == [1, 2] and result["interval"] is None
    assert collect([{"phase_drift": torch.tensor([1.0, torch.nan])}]) == {
        "phase_drift": [1.0, None]
    }
    with pytest.raises(FloatingPointError):
        collect([{"true_energy_drift": torch.tensor([torch.nan])}])
    with pytest.raises(ValueError):
        group_values(rows, {"views": 1, "strata": [1, 2]})


def test_fixed_contrasts_and_direction():
    base = np.arange(20, dtype=float).reshape(5, 4)
    for s, a, b, m in PRIMARY.values():
        arms = {arm: {m: base} for arm in conditions(configuration())[s]}
        arms[a][m] = base - 1.25
        out = compare(s, arms, weights(5, [1, 1, 2, 2], 100, 8))
        values = out[f"{a}-{b}"][m]
        assert values["mean"] == -1.25
        assert values["interval"] == pytest.approx([-1.25, -1.25])
        assert values["sd"] == 0


def test_encoding_refuses_nonfinite_and_existing(tmp_path):
    out = tmp_path / "record.json.gz"
    with pytest.raises(ValueError):
        publish(out, {"bad": float("inf")})
    assert not out.exists()
    publish(out, {"n": 3})
    with pytest.raises(FileExistsError):
        publish(out, {"n": 4})
