import pytest
import torch

from blackstar.language import METHODS, Transfer, build, predict
from blackstar.training import Settings


@pytest.mark.parametrize("method", METHODS)
def test_supervision(method):
    cfg = Settings()
    spec = {
        "model": "small",
        "method": method,
        "shape": {"width": 16, "heads": 2, "layers": 1, "context": 64},
        "size": 4,
    }
    task = Transfer(spec)
    model = build(spec)
    idx = task.sample(1, cfg, {"history": [], "exposure": {}})
    loss, tokens = task.loss(model, idx)
    loss.backward()
    assert loss.isfinite() and tokens >= cfg.batch and model.embedding.weight.grad.norm() > 0
    assert task.validate(model)["loss"] > 0
    assert len(predict(model, ["1", "22"], limit=2)) == 2
    assert torch.isfinite(model.embedding.weight).all()
