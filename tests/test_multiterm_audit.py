"""Small CPU checks of the exploratory multiterm study and its denominators."""

from dataclasses import replace

import pytest
import torch

from blackstar.generalization import multiterm as mt


def test_partition_and_bad_references():
    p = mt.Problem("test", "poly", "diff x**2", "2*x", (), 2)
    q = replace(p, prompt="diff x", answer="1")
    r = replace(p, prompt="diff 1", answer="0")
    train, dev, drops = mt._partition([p, q, r], [p, q], [p])
    assert train == [r] and dev == [q] and drops == {"train": 2, "validation": 1}
    assert mt._score(["x+x", None, "1|junk", "0"], [p, p, q, r]) == (0.25, 0.5)
    with pytest.raises(ValueError, match="reference"):
        mt._score(["invalid"], [replace(p, answer="invalid")])
    with pytest.raises(ValueError):
        mt._score([], [p])


def test_context_counts_match_actual_training():
    p = mt.Problem("train", "poly", "diff x", "1", (), 2)
    long = replace(p, prompt="diff " + "x+" * 24 + "x")
    study = mt.MultitermStudy([p, long], [p, long], {"context": 16})
    assert len(study.x) == len(study.train) == 1
    assert len(study.valid_x) == study.metadata["validation_loss_over_context"] == 1
    assert study.validation == [p, long]


@pytest.mark.parametrize("curriculum", [True, False])
def test_cpu_smoke_and_reload(tmp_path, curriculum, monkeypatch):
    kwargs = {
        "train": 36,
        "validation": 10,
        "test": 12,
        "batch": 2,
        "width": 16,
        "heads": 2,
        "layers": 1,
        "context": 96,
    }
    if curriculum:
        fit = mt.fit
        starts = []

        def checked_fit(factory, study, cfg, directory):
            if starts:
                previous = torch.load(starts[-1] / "best.pt", weights_only=True)["model"]
                for k, t in factory().state_dict().items():
                    assert torch.equal(t, previous[k])
            starts.append(directory)
            return fit(factory, study, cfg, directory)

        monkeypatch.setattr(mt, "fit", checked_fit)
        report, model, rows = mt.train_curriculum(tmp_path, steps_per_stage=1, **kwargs)
        assert report["stages"] == [2, 3] and report["total_steps"] == 2
        path = tmp_path / "stage_3"
    else:
        report, model, rows = mt.train_and_evaluate(tmp_path, steps=1, **kwargs)
        path = tmp_path
    assert report["n_test"] == len(rows) == 12
    assert (
        report["n_train"] + report["train_over_context"] + report["overlap_removed"]["train"]
        == 36
    )
    state = torch.load(path / "best.pt", weights_only=True)
    assert all(torch.equal(t, state["model"][k]) for k, t in model.state_dict().items())


def test_degree_twelve_derivative_exceeds_frozen_node_cap():
    text = "+".join(f"{i + 1}*x**{i}" for i in reversed(range(1, 12))) + "+1"
    assert mt.coefficients(text, "x", "real") is None
    assert mt._coefficients(text) == tuple((i, i + 1) for i in reversed(range(12)))
    assert mt._coefficients(text + "+") is None
    assert mt._coefficients(text + "|anything") is None
