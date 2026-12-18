import pytest
import torch
from torch.testing import assert_close

from blackstar import architectures as a
from examples.models import MODELS, objective, samples


@pytest.mark.parametrize("cls", MODELS)
def test_train_and_evaluate(cls):
    torch.manual_seed(5)
    model = cls()
    train, test = samples()
    opt = torch.optim.Adam(model.parameters())
    loss, _ = objective(model, train)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert sum(p.grad.abs().sum() for p in model.parameters()) > 0
    opt.step()
    assert objective(model.eval(), test)[1].isfinite()


def test_symplectic_and_reverse():
    step = a.SymplecticStep(2).double()
    z = torch.randn(4, dtype=torch.double)
    J = torch.autograd.functional.jacobian(lambda z: step(z, 0.1), z)
    omega = torch.eye(4, dtype=z.dtype).roll(2, 0)
    omega[2:] *= -1
    assert_close(J.T @ omega @ J, omega)
    assert_close(step(step(z, 0.1), -0.1), z)


def test_symbolic_and_symmetries():
    z = torch.randn(8, 2)
    m = a.SymbolicNet()
    h = torch.cat((z, torch.ones(8, 1)), 1)
    assert_close((h @ m.coefficients() * h).sum(1), m(z).flatten())
    field = a.Fourier2D()
    grid = torch.randn(2, 7, 11, 1)
    assert_close(field(grid.roll(2, 1)), field(grid).roll(2, 1))
    graph = a.MessageGraph()
    adj = torch.rand(1, 8, 8)
    assert_close(graph(z.flip(0)[None], adj.flip(1, 2)), graph(z[None], adj).flip(1))


def test_field_partials():
    x = torch.randn(10, 2, requires_grad=True)
    f = x[:, 0:1] ** 2 * x[:, 1:]
    assert_close(a.partial(a.partial(f, x, 0), x, 0), 2 * x[:, 1:])
