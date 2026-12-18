import math

import torch
from torch.testing import assert_close

from blackstar import EnergyModel, FourierOperator1d, GaussianRegressor, NeuralODE
from blackstar.operators import rk4
from examples.dynamics import benchmark


def test_rk4_convergence():
    z = torch.tensor([1.0], dtype=torch.float64)

    def step(x, dt):
        return rk4(lambda v: -v, x, dt)

    exact = math.exp(-0.2)
    assert abs(step(step(z, 0.1), 0.1) - exact) < abs(step(z, 0.2) - exact) / 12


def test_multistep_gradient():
    model = NeuralODE()
    initial = torch.randn(5, 2, requires_grad=True)
    result = model(initial, 0.1, 8)
    assert result.shape == (5, 8, 2)
    result[:, -1].square().mean().backward()
    assert initial.grad.norm() > 0
    assert model.field[0].weight.grad.norm() > 0


def test_fourier_periodic_shift_and_resolution():
    model = FourierOperator1d(width=4, modes=6, layers=2).double()
    for size in [7, 16, 31]:
        x = torch.randn(3, size, 1, dtype=torch.float64)
        y = model(x)
        assert_close(model(x.roll(2, 1)), y.roll(2, 1))
        assert y.shape == x.shape
        y.square().mean().backward()
        assert model.net[1].weights.grad.norm() > 0


def test_energy_pair_ranking():
    model = EnergyModel()
    x = torch.randn(12, 2)
    assert_close(model.ranking_loss(x, x), torch.tensor(math.log(2)))
    model.ranking_loss(x, x + 1).backward()
    assert model.score[0].weight.grad.norm() > 0


def test_gaussian_likelihood():
    model = GaussianRegressor()
    x = torch.randn(5, 1)
    assert (model(x).scale > 0).all()
    model.nll(x, x.square()).backward()
    assert model.net[0].weight.grad.norm() > 0


def test_linear_control():
    results = benchmark(0, 7, 2)
    assert results["linear_fit"]["rmse"] < 1e-11
    assert results["rk4"]["rmse"] < results["euler"]["rmse"]


def test_duffing_reference_refinement():
    from examples.dynamics import field, propagate

    q = torch.linspace(1.1, 1.5, 32, dtype=torch.float64)
    start = torch.stack((q, torch.zeros_like(q)), -1)

    def solve(n):
        def step(z):
            for _ in range(n):
                z = rk4(lambda state: field(state, 1), z, 0.1 / n)
            return z

        return propagate(step, start)

    assert (solve(8) - solve(16)).abs().max().item() < 1e-6
