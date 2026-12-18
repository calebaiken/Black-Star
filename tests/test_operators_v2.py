import pytest
import torch

from blackstar.benchmarks_v2.functions import data, draw, partitions, reference, sample
from blackstar.benchmarks_v2.operator import FieldStep, configuration, fit, restore
from blackstar.benchmarks_v2.spectral import evolve, rmse


@pytest.mark.parametrize("system", ["heat", "burgers"])
def test_initial_conditions_mean_and_independent_integrator(system):
    f = draw(8, 17)
    initial = sample(f, 128)
    nu = f.diffusivity
    assert initial.mean(1).abs().max() < 1e-14
    assert rmse(initial, reference(system, f, 128, 0.0)) < 1e-11
    truth = reference(system, f, 128, 0.2)
    assert truth.mean(1).abs().max() < 1e-12
    assert rmse(truth, evolve(system, initial, nu, 0.2, True, 4)) < 2e-7
    coarse = evolve(system, sample(f, 32), nu, 0.2, False)
    fine = evolve(system, initial, nu, 0.2, False)
    assert rmse(fine, truth) < rmse(coarse, truth[:, ::4]) / 8


def test_operator_paired_views():
    cfg = configuration()
    parts = partitions(cfg)
    values = {name: data(cfg, "heat", name, rows, 32) for name, rows in parts.items()}
    x, nu, y, _ = values["test"]
    noisy, _, targets, _ = values["noisy"]
    assert not torch.equal(x, noisy) and torch.equal(y[1], targets[1])
    assert torch.equal(x, values["interior_parameter"][0])
    assert not torch.equal(nu, values["interior_parameter"][1])
    assert not torch.equal(x, values["new_modes"][0])


@pytest.mark.parametrize("method", ["fourier", "branch_trunk"])
def test_operator_gradients_and_restore(method, tmp_path):
    cfg = configuration() | {"train": 32, "validation": 4, "steps": 2}
    fit(tmp_path / method, cfg, "heat", method, 7)
    model, record = restore(tmp_path / method / "model.pt")
    assert record["step"] == 2
    for n in cfg["grids"]:
        x = torch.rand(3, n)
        y = model(x, torch.ones(3, 1) * 0.2)
        assert y.shape == x.shape
        y.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with pytest.raises(ValueError):
        FieldStep(method)(torch.rand(4, 9), torch.rand(4, 1))


def test_calibration_uses_function_maxima_and_independent_quantile():
    from blackstar.benchmarks_v2.calibration import band_statistics, calibrate, evaluate

    pred = torch.tensor([[[1.0, 0.0], [2.0, 1.0]], [[1.0, 2.0], [3.0, 1.0]]])
    target = torch.tensor([[0.0, 1.0], [2.0, 2.0]])
    scores, _, _ = band_statistics(pred, target, 0.1)
    torch.testing.assert_close(scores, torch.tensor([10.0, 10.0]))
    result = calibrate(torch.arange(127, dtype=torch.double), 0.9)
    assert result == {"rank": 116, "count": 127, "multiplier": 115.0}
    assert evaluate(pred, target, result, 0.1)["coverage"] == 1.0
    with pytest.raises(ValueError):
        calibrate(scores, 0.99)
    pred[0, 0, 0] = float("nan")
    assert evaluate(pred, target, result, 0.1)["status"] == "nonfinite"
