import math

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from torch.testing import assert_close

from blackstar import (
    DeepONet,
    EquationLibrary,
    HamiltonianNet,
    MechanicalLagrangian,
    OscillatorPINN,
    PairwiseForce,
    StateTransformer,
    TokenTransformer,
)
from blackstar.oscillator import energy, midpoint_residual, trajectories
from examples.compare import run


@pytest.fixture(autouse=True)
def setup():
    torch.manual_seed(123)
    torch.set_num_threads(1)


@pytest.mark.parametrize("tokens", [False, True])
def test_no_looking_ahead(tokens):
    if tokens:
        model = TokenTransformer(16)
        x = torch.randint(16, (2, 8))
        alt = (x + 1) % 16
    else:
        model = StateTransformer(2)
        x = torch.randn(2, 8, 2)
        alt = -x
    y = model(x)
    alt[:, :5] = x[:, :5]
    assert_close(y[:, :5], model(alt)[:, :5])
    assert not torch.equal(y[:, 5:], model(alt)[:, 5:])
    if tokens:
        F.cross_entropy(y[:, :-1].flatten(0, 1), x[:, 1:].flatten()).backward()
        assert model.embedding.weight.grad.norm() > 0


def test_context_and_heads():
    with pytest.raises(ValueError):
        StateTransformer(2, width=7, heads=2)
    model = StateTransformer(2, context=3)
    x = torch.randn(2, 4, 2)
    with pytest.raises(ValueError):
        model(x)
    assert model.rollout(x, 5).shape == (2, 5, 2)


class Quadratic(nn.Module):
    def forward(self, x):
        return 0.5 * x.square().sum(-1, keepdim=True)


def test_hamiltonian_sign_and_coordinate_order():
    model = HamiltonianNet(dof=2)
    model.energy = Quadratic()
    q, p = torch.randn(2, 5, 2)
    with torch.no_grad():
        assert_close(model(torch.cat((q, p), -1)), torch.cat((p, -q), -1))


def test_hamiltonian_continuous_invariant():
    model = HamiltonianNet(dof=2).double()
    z = torch.randn(10, 4, dtype=torch.float64, requires_grad=True)
    dh = torch.autograd.grad(model.energy(z).sum(), z)[0]
    assert (model(z) * dh).sum(-1).abs().max() < 1e-12


def test_euler_lagrange():
    model = MechanicalLagrangian(dof=2)
    model.potential = Quadratic()
    z = torch.randn(6, 4, requires_grad=True)
    q, v = z.chunk(2, dim=-1)
    assert (model.mass > 0).all()
    dl = torch.autograd.grad(model.lagrangian(z).sum(), z)[0]
    assert_close(dl, torch.cat((-q, v * model.mass), dim=-1))
    with torch.no_grad():
        assert_close(model(z), torch.cat((v, -q / model.mass), dim=-1))


@pytest.mark.parametrize("cls", [HamiltonianNet, MechanicalLagrangian])
def test_trainable_derivatives(cls):
    model = cls()
    state = torch.randn(12, 2)
    model(state).square().mean().backward()
    assert not state.requires_grad
    assert next(model.parameters()).grad.norm() > 0
    assert any(
        p.grad is not None and p.grad.norm() > 0 for p in model.parameters() if p.ndim == 2
    )


def test_graph_equivariance_and_internal_forces():
    model = PairwiseForce().double()
    x = torch.randn(3, 6, 3, dtype=torch.float64)
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, dtype=x.dtype))
    perm = torch.randperm(6)
    forces = model(x)
    assert_close(model(x[:, perm] @ rotation + 3), forces[:, perm] @ rotation)
    assert forces.sum(1).abs().max() < 1e-12
    assert torch.linalg.cross(x, forces).sum(1).abs().max() < 1e-12


def test_pinn_initial_conditions_and_training():
    model = OscillatorPINN()
    t = torch.zeros(1, 1, requires_grad=True)
    x = model(t)
    assert x.item() == 1
    assert torch.autograd.grad(x.sum(), t)[0].item() == 0
    grid = torch.linspace(0, 2, 32)[:, None]
    loss = model.residual(grid).square().mean()
    loss.backward()
    assert model.correction[0].weight.grad.norm() > 0
    with torch.no_grad():
        assert_close(model.residual(grid).square().mean(), loss.detach())


def test_pinn_second_derivative():
    model = OscillatorPINN()
    model.correction = nn.Identity()
    t = torch.linspace(0, 1, 11)[:, None]
    assert_close(model.residual(t), 6 * t + 1 + t**3)


def test_operator_gradient():
    model = DeepONet(8, coordinates=2)
    field = model(torch.randn(4, 8), torch.randn(7, 2))
    assert field.shape == (4, 7)
    field.square().mean().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_symbolic_terms():
    model = EquationLibrary()
    with torch.no_grad():
        model.coefficients[1] = -1
        model.coefficients[6] = -0.5
    states = torch.randn(4, 2)
    q = states[:, 0]
    assert_close(model(states), -q - 0.5 * q**3)
    assert model.equation() == {"q": -1.0, "q^3": -0.5}


def test_midpoint_and_exact_solution():
    trajectory = trajectories(torch.ones(1), torch.zeros(1), 100, 0.1)
    assert_close(energy(trajectory), torch.full((1, 100), 0.5))
    a = trajectory[:, :-1]
    b = trajectory[:, 1:]
    assert midpoint_residual(a, b, 0.1).abs().max() < 0.00009
    assert midpoint_residual(b, a, 0.1).abs().max() > 0.1


def test_compare_checkpoint(tmp_path):
    metrics = run(steps=2, output=tmp_path)
    for name in ("baseline", "guided"):
        saved = torch.load(tmp_path / f"{name}.pt", weights_only=True)
        model = StateTransformer(**saved["config"])
        model.load_state_dict(saved["state_dict"])
        assert math.isfinite(metrics["1.25"][name]["rollout_rmse"])
        assert model.rollout(torch.zeros(1, 1, 2), 4).isfinite().all()
