import pytest
import torch

from blackstar.rotary import PRESETS, RotaryDecoder


def test_rotary_cache_grad_and_mask():
    model = RotaryDecoder(32, 4, 2, 10)
    ids = torch.randint(0, 200, (2, 9))
    logits, aux = model(ids, auxiliary=True)
    first, cache = model.decode(ids[:, :8])
    last, _ = model.decode(ids[:, 8:], cache)
    torch.testing.assert_close(torch.cat([first, last], 1), logits)
    (logits.square().mean() + aux.square().mean()).backward()
    assert all(p.grad.isfinite().all() and p.grad.norm() > 0 for p in model.parameters())
    with pytest.raises(ValueError):
        model.decode(ids, cache)


def test_model_sizes():
    with torch.device("meta"):
        for params, (lo, hi) in zip(PRESETS.values(), [(1, 5), (10, 25), (50, 100)]):
            model = RotaryDecoder(**params)
            assert lo * 1e6 <= sum(p.numel() for p in model.parameters()) <= hi * 1e6
