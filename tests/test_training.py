import random
from dataclasses import replace

import pytest
import torch
from torch import nn

from blackstar.training import Settings, fit, load


class Regression:
    def __init__(self):
        self.metadata = {"dataset": "unit-test"}

    def sample(self, step, cfg, log):
        return torch.randn(cfg.batch, 1) * random.random()

    def loss(self, model, x):
        return (model(x) - x).square().mean(), len(x)

    def validate(self, model):
        return {"loss": 1.0}


def test_resume_and_selection(tmp_path):
    cfg = Settings(steps=7, accumulate=2, validate_every=2)

    def run(name, settings=cfg, **kwargs):
        return fit(
            lambda: nn.Sequential(nn.Dropout(0.2), nn.Linear(1, 1)),
            Regression(),
            settings,
            tmp_path / name,
            **kwargs,
        )

    full = run("full")
    run("split", stop_at=3)
    other = run("split", resume=True)
    assert full["history"] == other["history"]
    assert full["tokens"] == 7 * 2 * cfg.batch
    for k, v in load(tmp_path / "full" / "last.pt")["model"].items():
        assert torch.equal(v, load(tmp_path / "split" / "last.pt")["model"][k])
    with pytest.raises(ValueError):
        run("split", replace(cfg, seed=9), resume=True)
    with pytest.raises(FileExistsError):
        run("full")
    assert run("early", replace(cfg, patience=1, schedule="constant"))["step"] == 4
    assert load(tmp_path / "early" / "best.pt")["step"] == 2
