import pytest
import torch

from blackstar.composition.design import Study
from blackstar.composition.locality_score import grade
from blackstar.composition.locality_tasks import LocalReader, inputs
from blackstar.composition.readers import copy_roles
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep


def test_shift_logit_structural_intervention_and_gradients():
    texts = ["diff (2)*((x*x)+(3))**4", "diff (x+x)*((2)*((x*x)+(3))**4)"]
    model = LocalReader()
    global_scores = model(*inputs(texts, "global"))
    for method in ("focus", "subtree"):
        scores = model(*inputs(texts, method))
        torch.testing.assert_close(scores[:, 1:], global_scores[:, 1:], atol=0, rtol=0)
        if method == "subtree":
            torch.testing.assert_close(scores[0, 0], scores[1, 0], atol=0, rtol=0)
        model.zero_grad()
        scores.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
        with pytest.raises(ValueError):
            inputs(["diff x**2+x**3"], method)


def test_fresh_derivatives_and_source_labels():
    catalog = Study("locality")
    keys = set()
    for stage in ("smoke", "pilot", "confirm"):
        for part in ("development", "test"):
            for group in catalog.data(stage, part).values():
                for row in group:
                    keys.update((row["input_key"], row["derivative_key"]))
                    result = copy_roles(row["prompt"], row["tags"]).record()
                    assert grade(result, row)["joint"]
                    result["shift"] = None
                    failure = grade(result, row)
                    assert failure["abstain"] and failure["operands"] and not failure["joint"]
    assert len(keys) == 2976


def test_locality_training_restore_and_score(tmp_path):
    run = Run(Study("locality"), "smoke")
    train, lock, raw, out = (tmp_path / k for k in ("train", "lock", "raw", "out"))
    sweep(run, train, interrupt=True)
    assert seal(run, train, lock)["fits"] == 3
    score(Locked(run, train, lock), raw)
    report = analyze(run, raw, lock, out)
    assert len(report["primary"]) == 4
    assert report["attempts"] == 72
