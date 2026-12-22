from pathlib import Path

import pytest
import torch

from blackstar.autonomy import signals, signals_score
from blackstar.autonomy.readability import decomposition, differential, inspect, recover
from blackstar.autonomy.signals_data import block
from blackstar.composition.physics_data import decode_array
from blackstar.geometry.records import read
from blackstar.jepa.auxiliary import Predictive
from blackstar.jepa.training import backbone

PLAN = read(Path("configs/autonomy_signals.json"))


def synthetic(forced=False, development=True):
    return block(
        PLAN,
        "smoke",
        [
            {
                "radius": 6789 + i * 123,
                "k": 81 + i * 20,
                "cos": 0.23 if forced else 0.0,
                "sin": 0.1 if forced else 0.0,
                "phase": 98764,
                "drive": 0,
            }
            for i in range(4)
        ],
        development,
        forced,
    )


def test_conditioning_matches_independent_autograd_on_each_row():
    torch.manual_seed(47)
    net = signals.build(PLAN, "base")
    x = torch.randn(4, 3, dtype=torch.double)
    y, j = differential(net.encoder, x)
    for i in range(4):
        torch.testing.assert_close(j[i], torch.autograd.functional.jacobian(net.encoder, x[i]))
    torch.testing.assert_close(y, net.encoder(x))
    recovered, residual = recover(net.encoder, y, x.mean(0))
    assert residual.max() < 1e-9
    torch.testing.assert_close(recovered, x, rtol=0, atol=1e-8)
    assert inspect(net, x, y, x.mean(0))["inverse_recovered"].all()
    with torch.no_grad():
        net.encoder[0].weight.zero_()
    result = inspect(net, x, net.encoder(x), x.mean(0))
    assert not result["inverse_recovered"].any()
    assert result["inverse_residual"].max() < 1e-12


def test_signed_error_decomposition_including_perfect_cancellation():
    y = torch.ones(3, 13, 2, dtype=torch.double)
    result = decomposition(y, y * 2, y, 12)
    assert (result["cross_12"] == -2).all()
    assert (result["mse_12"] == 0).all() and result["closure_12"].max() == 0
    with pytest.raises(ValueError):
        decomposition(y, y, y * 0, 1)


def test_supplied_force_response_matches_independent_ivp():
    x, ref, checks = synthetic(True, False)
    truth = decode_array(ref["states"])
    exact = signals_score.direct(PLAN, "exact", None, x, True)
    raw = signals_score.direct(PLAN, "exact", None, x, False)
    torch.testing.assert_close(decode_array(exact["path"]), truth, atol=1e-11, rtol=0)
    assert (decode_array(raw["path"]) - truth).abs().max() > 0.05
    assert checks["forced_analytic_max"] < 1e-9
    with pytest.raises(ValueError):
        signals_score.particular(torch.arange(3), torch.ones(4, 1), torch.zeros(4, 2), nu=1)


@pytest.mark.parametrize("name", PLAN["models"])
def test_finite_mechanism_gradients_without_target_leak(name):
    x, ref, _ = synthetic()
    dev = {tag: {"inputs": x, "states": ref["states"]} for tag in ("train", "validation")}
    ids = list(range(16))
    bank = {"order": [ids] * 4, "shuffle": [ids[4:] + ids[:4]] * 4}
    task = signals.SignalTask(PLAN, "smoke", name, 51, dev, bank, {})
    torch.manual_seed(17)
    model = signals.build(PLAN, name)
    value, count = task.loss(model, ids, 1)
    assert torch.isfinite(value) and count == sum(task.supervised)
    value.backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    before = signals_score.direct(PLAN, name, model, x, False)
    task.y[:, 1:] *= -999
    assert signals_score.direct(PLAN, name, model, x, False) == before
    if name in signals.MATCH:
        r = task.trace
        assert r["weighted_norm"] == pytest.approx(r["primary_norm"] * 0.1, rel=1e-10)
    if isinstance(model, Predictive) and model.target is not None:
        assert all(p.grad is None for p in model.target.parameters())
        assert (
            task.trace["auxiliary_norm"] == 0
            if name == "detached"
            else task.trace["auxiliary_norm"] > 0
        )
    if name != "rotation":
        net = backbone(model)
        pred, _ = signals.advance(net, task.x, 0.1, 8)
        torch.testing.assert_close(pred, net(task.x, 0.1, 8), rtol=0, atol=0)


def test_gradient_scaling_is_detached_and_bounded():
    net = torch.nn.Linear(1, 1, bias=False).double()
    x = net.weight.sum()
    scale, trace = signals.scale(x, -x, net, PLAN["head"], True)
    assert scale == 0.1 and trace["cosine"] == -1.0
    scale, _ = signals.scale(x, x * 1e-8, net, PLAN["head"], True)
    assert scale == 100.0
    scale, _ = signals.scale(x, x * 0, net, PLAN["head"], True)
    assert scale == 0.0
