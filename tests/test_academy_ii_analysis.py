from pathlib import Path

import numpy as np
import pytest

from blackstar.academy_ii.analysis import estimate, outcomes, weights
from blackstar.academy_ii.config import settings
from blackstar.academy_ii.data import equation
from blackstar.academy_ii.evaluate import (
    FIXED,
    ROUTES,
    eligible,
    external,
    filenames,
    methods_and_seeds,
    record,
    recover,
)
from blackstar.academy_ii.holdout import paired
from blackstar.academy_ii.lock import check_grid, checked_checkpoint, forgetting
from blackstar.academy_ii.metrics import summarize
from blackstar.academy_ii.predictions import Answer
from blackstar.academy_ii.problems import FAMILIES, row
from blackstar.academy_ii.report import compress, score, tables, unpack


def test_same_target_and_crossed_resampling():
    a = row("target", "diff 3*x**2+1", "6*x**1")
    b = row("target", "diff 3*x**2+2", "6*x**1")
    c = row("target", "diff 4*x**2+1", "8*x**1")
    rng = np.random.default_rng(123)
    w = weights([a, b, c], 100, rng)
    np.testing.assert_array_equal(w[:, 0], w[:, 1])
    np.testing.assert_allclose(w.sum(1), 1)
    assert set(w[:, 2]) == {0, 1 / 3, 1}
    eqs = [equation("parameter", k, 5, root) for k in (1, 2) for root in (4, 5)]
    crossed = weights(eqs, 100, rng)
    np.testing.assert_allclose(crossed.sum(1), 1)
    # Frequency of a cell is the product of the two marginal frequencies.
    np.testing.assert_allclose(crossed[:, 0] * crossed[:, 3], crossed[:, 1] * crossed[:, 2])
    with pytest.raises(ValueError, match="full coefficient"):
        weights(eqs[:-1], 100, rng)
    with pytest.raises(ValueError, match="one stratum"):
        weights([a, eqs[0]], 1, rng)


def test_joint_pair_indicators_and_forgetting():
    a = row("parameter", "3+5", "8")
    values = [[0, 1], [1, 0], [1, 1]]
    actual = outcomes([a, next(paired(a))], values)
    np.testing.assert_array_equal(actual, [[0, 0], [1, 0], [1, 1]])
    curve = [
        {
            "step": i,
            **{family + "_exact": v for family in FAMILIES},
            **{family + "_loss": loss for family in FAMILIES},
        }
        for i, v, loss in [(25, 0.5, 1.0), (50, 0.8, 0.2), (75, 0.6, 0.5)]
    ]
    result = forgetting(curve)["add"]
    assert result["peak_step"] == 50 and result["final"] == 0.6
    assert result["accuracy_drop"] == pytest.approx(0.2)
    assert result["loss_increase"] == pytest.approx(0.3)


def test_prediction_and_checkpoint_guards(tmp_path):
    with pytest.raises(ValueError, match="outside"):
        external(Path("runs/inside"))
    with pytest.raises(ValueError, match="incomplete"):
        check_grid({}, settings())
    a = row("parameter", "diff 3*x**2+1", "6*x**1")
    b = row("parameter", "2+3", "5")
    path = tmp_path / "answers"
    output = [Answer("6*x"), Answer(None, "unterminated")]
    digest = record(path, [a, b], output)
    assert a.prompt not in path.read_text() and a.answer not in path.read_text()
    assert recover(path, digest, [a, b]) == output
    with pytest.raises(ValueError, match="order"):
        recover(path, digest, [b, a])
    with pytest.raises(ValueError, match="changed"):
        recover(path, "0" * 64, [a, b])
    with pytest.raises(FileExistsError):
        record(path, [a, b], output)
    (tmp_path / "last.pt").write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="bytes changed"):
        checked_checkpoint(tmp_path, "last", {"checkpoints": {"last": {"file_sha256": digest}}})


def test_end_to_end_artificial_grid(tmp_path):
    # Synthetic outcomes only. Nothing from the final evaluation is consulted.
    cfg = settings()
    cfg["uncertainty"]["draws"] = 80
    methods = methods_and_seeds(cfg)
    assert len(methods) == 29 and len(filenames(cfg)) == 79
    assert {k for k in methods if len(methods[k]) == 1} == set(FIXED)
    a = row("parameter", "2+3", "5")
    b = row("parameter", "diff 4*x**3+3", "12*x**2")
    samples = {
        "public": [
            a,
            b,
            next(paired(a)),
            next(paired(b)),
            row("degree", "diff 5*x**7", "35*x**6"),
        ],
        "blind": [row("blind", "5+8", "13"), row("blind", "diff 6*x**8", "48*x**7")],
    }
    lock = {"fits": {}}
    paths, files = {}, {}
    for kind, rows in samples.items():
        folder = paths[kind] = tmp_path / kind
        folder.mkdir()
        files[kind] = {}
        for method, seeds in methods.items():
            subset = eligible(method, rows)
            for seed in seeds:
                name = f"{method}-{seed}"
                if method not in ROUTES and method not in FIXED:
                    lock["fits"][name] = {
                        "forgetting": {
                            f: {"accuracy_drop": 0, "loss_increase": 0} for f in FAMILIES
                        }
                    }
                output = [
                    Answer("0" if method == "small_strict" and seed == 7 else r.answer)
                    for r in subset
                ]
                files[kind][name + ".jsonl"] = record(
                    folder / (name + ".jsonl"), subset, output
                )
    scores, indicators = score(samples, paths, files, cfg)
    rows = samples["public"] + samples["blind"]
    assert scores["symbolic"]["fixed"] == summarize(rows, [Answer(r.answer) for r in rows])
    assert scores["parsed_units"]["8"]["parameter"]["n"] == 1
    est = estimate(rows, indicators, scores, lock, cfg)
    assert est == estimate(rows, indicators, scores, lock, cfg)
    effect = est["paired_differences"]["small_strict - small_shuffle"]["syntax"]
    assert effect["values"] == [-1.0, 0.0, 0.0] and effect["mean"] == pytest.approx(-1 / 3)
    assert effect["group_interval"] == pytest.approx([-1 / 3, -1 / 3])
    assert est["estimates"]["symbolic"]["degree"]["sd"] is None
    assert est["paired_differences"]["reader_units - parsed_units"]["degree"]["sd"] == 0
    tables(tmp_path, est, scores)
    compress(tmp_path / "test.gz", est)
    assert unpack(tmp_path / "test.gz") == est
    with pytest.raises(FileExistsError):
        compress(tmp_path / "test.gz", est)
    scores["small_strict"].pop("9")
    with pytest.raises(ValueError, match="seed matching"):
        estimate(rows, indicators, scores, lock, cfg)


def test_training_frequency_control_and_second_oracle():
    from blackstar.academy_ii.diagnostics import baselines, crosscheck, distributions
    from blackstar.academy_ii.metrics import grade

    a = row("parameter", "4+5", "9")
    b = row("parameter", "4+6", "10")
    c = row("family", "2*6", "12")
    with pytest.raises(ValueError, match="train only"):
        distributions([a])
    train = [row("train", s, str(y)) for s, y in [("2+7", 9), ("3+6", 9), ("2+8", 10)]]
    results = baselines([a, b, c], distributions(train))
    assert results["parameter"]["add"]["mode_accuracy"] == 0.5
    assert results["parameter"]["add"]["expected_draw_accuracy"] == 0.5
    assert results["family"]["multiply"]["supported"] == 0
    for text, status in [
        ("8+1", "agreed_verified"),
        ("2", "agreed_mismatch"),
        ("", "ungradable"),
    ]:
        p = Answer(text)
        assert crosscheck(a, p, grade(a, p)) == status
