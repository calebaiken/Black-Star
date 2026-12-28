"""The raw interval replay works on integer counts and never imports a grader."""

import numpy as np
import pytest

from examples.check_academy_intervals import MASS, N, check, design, effect, series


def test_group_mass_and_crossed_equation_draws():
    prompts, params = {}, {}
    for i in range(46):
        params[f"s{i}"] = ("add", str(i // 2))
    for i in range(12):
        for k in range(8):
            uid = f"q{i}/{k}"
            params[uid] = ("linear", str(k))
            prompts[uid] = f"solve {i + 1}*x+1={(i + 1) * k + 1}"
    for i in range(25):
        params[f"p{i}"] = ("power", f"p{i}")
    rows, weights, subs = design(params, prompts)
    assert weights.shape == (N, len(rows))
    assert np.all(subs.sum(1) == 16)
    adds, equations, derivatives = np.split(weights, [46, 142], axis=1)
    for block in (adds, equations, derivatives):
        assert np.all(block.sum(1) == MASS)
    assert np.array_equal(adds[:, ::2], adds[:, 1::2])
    a = equations.reshape(N, 12, 8)
    assert np.array_equal(a * MASS, a.sum(axis=2, keepdims=True) * a.sum(axis=1, keepdims=True))
    prompts["q1/1"] = prompts["q0/1"]
    with pytest.raises(ValueError, match="reused"):
        design(params, prompts)


def test_pairing_before_bootstrap_can_cancel_all_group_variation():
    a = np.array([[1, 1], [2, 0], [0, 2]])
    counts = [[3, 0], [0, 3], [3, 0], [0, 3], [0, 0]]
    replay = series(counts, a, np.ones(2, dtype=np.int64))
    assert replay.tolist() == [15, 15, 15, 15, 0, 12, 12, 12]


def test_two_interaction_directions():
    raw = {
        "parameter": {
            "small_strict_start": 4,
            "small_shuffle_start": 20,
            "small_strict_cosine": 10,
            "small_shuffle_cosine": 14,
        },
        "decrement": {"crossed": 10, "original": 7},
        "decrement_wide": {"crossed": 12, "original": 2},
    }
    assert effect(raw, "order_by_rate", "small_strict-shuffle_start-cosine") == -12
    assert effect(raw, "wide_minus_base", "crossed-original") == 7
    with pytest.raises(ValueError, match="decay"):
        effect(raw, "order_by_rate", "small_strict-shuffle_start")


def test_integer_quantiles_handle_negative_effects_and_detect_changed_endpoints():
    # Sorted ranks are 124.975 and 4874.025, zero based.
    values = [0] * 5 + list(range(2499, -2501, -1))
    expected = {
        "values": [0] * 5,
        "mean": 0,
        "sd": 0,
        "group95": [-2375.025 / 5000, 2374.025 / 5000],
    }
    check(values, 5000, expected)
    with pytest.raises(ValueError, match="draw count"):
        check(values[:-1], 5000, expected)
    expected["group95"][1] -= 1e-7
    with pytest.raises(ValueError, match="interval"):
        check(values, 5000, expected)
