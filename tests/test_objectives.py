import pytest
import torch

from blackstar.objectives import Objective


@pytest.mark.parametrize("mode", ["fixed", "adaptive", "ramp"])
def test_gradients(mode):
    x = torch.tensor([1.0], requires_grad=True)
    keys = ("boundary", "initial", "equation", "verification", "symmetry", "conservation")
    obj = Objective(dict.fromkeys(keys, 0.1), {"data": 2}, mode)
    total, log = obj({"data": x, **dict.fromkeys(keys, x - 2)}, [x], 0.5, True)
    assert log["data"]["mse"] == 0.25 and log["boundary"]["cosine"] == -1
    total.backward()
    assert x.grad.isfinite()
    with pytest.raises(ValueError):
        obj({"data": x, **dict.fromkeys(keys, x.detach())}, [x])
