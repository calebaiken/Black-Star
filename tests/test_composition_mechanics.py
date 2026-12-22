import math

import pytest
import torch

from blackstar.architectures import SymplecticStep
from blackstar.composition.frequency import OBJECTIVES, HarmonicRate, action, rotate
from blackstar.composition.interactions import GRAPHS, Interaction, exact_force, exact_potential
from blackstar.composition.potentials import (
    FAMILIES,
    PotentialMap,
    duffing_force,
    duffing_potential,
)
from blackstar.geometry.data import as_real
from blackstar.geometry.maps import map_diagnostics
from blackstar.geometry.measure import transformations
from blackstar.geometry.particles import Particles, angular
from blackstar.geometry.reference import pack, unpack
from blackstar.mechanics import gradient


def graph():
    return Particles(
        as_real([[[0.3, -0.5], [0.7, 0.8], [1.2, -0.6], [-0.4, 0.3]]]),
        as_real([[[0.6, 0.2], [-0.1, 0.4], [-0.4, -0.8], [0.8, -0.2]]]),
        as_real([[[0.7], [1.5], [0.8], [2.0]]]),
        as_real([[[0, 1, 0, 0.3], [1, 0, 0.8, 0], [0, 0.8, 0, 0], [0.3, 0, 0, 0]]]),
    )


@pytest.mark.parametrize("kind", FAMILIES)
def test_continuous_bound_and_map(kind):
    torch.manual_seed(76)
    model = PotentialMap(kind).double()
    torch.manual_seed(76)
    old = SymplecticStep(1, 24).double()
    z = as_real([[0.8, 0.6], [-0.3, -0.4]])
    if kind == "bounded":
        assert torch.equal(model(z, 0.1), old(z, 0.1))
    stats = map_diagnostics(lambda y: model(y, 0.1), z, autonomous_reversible_system=True)
    assert max(v.max() for v in stats.values()) < 1e-12
    q = z[:, :1]
    eps = 1e-5
    fd = (model.potential(q - eps) - model.potential(q + eps)) / (2 * eps)
    torch.testing.assert_close(model.force(q), fd, atol=3e-9, rtol=1e-9)
    model.force(q).square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    bound = model.confinement_scale(z)
    if kind in ("tail", "polynomial", "hybrid"):
        assert (bound >= q.abs().flatten()).all()
        far = (bound + 1)[:, None]
        for side in (-1, 1):
            assert (model.potential(side * far).squeeze(1) > model.energy(z)).all()
    else:
        assert bound is None


def test_confinement_is_not_discrete_stability():
    model = PotentialMap("polynomial").double()
    start = as_real([[1, 0]])
    with torch.no_grad():
        model.potential.raw.fill_(-1e3)
    assert (model.potential.coefficients >= 0.02).all()
    assert model(start, 30)[0, 0].abs() > model.confinement_scale(start)[0]
    with pytest.raises(ValueError):
        model(as_real([[1, 1, 0, 0]]), 0.1)
    torch.testing.assert_close(-gradient(duffing_potential, start), duffing_force(start))
    with torch.no_grad():
        model.potential.raw.fill_(math.nan)
    with pytest.raises(ValueError):
        model.confinement_scale(start)


@pytest.mark.parametrize("kind", OBJECTIVES)
def test_rate_derivative_phase_and_gradients(kind):
    torch.manual_seed(11)
    model = HarmonicRate(kind).double()
    z, k = as_real([[0.8, 0.1], [0.0, -1.5]]), as_real([[0.8], [1.4]])
    times = as_real([0.1, 0.4, 1.6, 3.2])
    truth = rotate(z[:, None], k[:, None].sqrt() * times[None, :, None])
    rate = model.rate(action(z), k)
    if model.has_energy:
        i = action(z)
        fd = (model.hamiltonian(i + 1e-5, k) - model.hamiltonian(i - 1e-5, k)) / 2e-5
        torch.testing.assert_close(rate, fd, atol=1e-9, rtol=1e-8)
    else:
        with pytest.raises(ValueError):
            model.hamiltonian(action(z), k)
    if kind == "context":
        torch.testing.assert_close(rate, model.rate(action(z) * 3, k))
    stats = map_diagnostics(lambda x: model(x, k, 0.1), z, autonomous_reversible_system=True)
    assert max(v.max() for v in stats.values()) < 1e-12
    loss = model.loss(z, k, action(z) * k.sqrt(), k.sqrt(), times, truth)
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        torch.testing.assert_close(model(z, k, 0.1), z)
        assert not torch.allclose(z, truth[:, 0])
        # An identity prediction exactly conserves I while missing all phase advance.
        assert model.rate(action(z), k).abs().max() == 0
    with pytest.raises(ValueError):
        model.rate(-action(z), k)
    with pytest.raises(ValueError):
        model(z, -k, 0.1)


@pytest.mark.parametrize("method", GRAPHS)
def test_equal_size_and_scope(method):
    torch.manual_seed(92)
    model = Interaction(method).double()
    batch, k = graph(), as_real([[0.5]])
    assert sum(x.numel() for x in model.parameters()) == 1010
    field = model(batch.q, batch.edges, k)
    field.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    for name, (motion, order) in transformations(4).items():
        moved = batch.transform(motion, order)
        error = model(moved.q, moved.edges, k) - motion.vectors(field[:, order])
        if method != "message" or name == "permutation":
            assert error.norm() / field.norm() < 1e-10
    if method in ("symmetric", "potential"):
        assert field.sum(1).norm() < 1e-12
        assert angular(batch.q, field).abs().max() < 1e-12

    def step(state):
        q, p = unpack(state)
        tmp = Particles(q, p, batch.mass, batch.edges)
        nxt = tmp.advance(lambda x, edges: model(x, edges, k), 0.04)
        return pack(nxt.q, nxt.p)

    result = map_diagnostics(step, pack(batch.q, batch.p), autonomous_reversible_system=True)
    assert result["reversibility_rmse"] < 1e-12
    if method == "potential":
        assert result["symplectic_defect"] < 1e-12
    if method == "symmetric":
        assert result["symplectic_defect"] > 1e-7
    with pytest.raises(ValueError):
        model(batch.q, batch.edges, -k)


@pytest.mark.parametrize("alpha", [0.5, 1.0, 1.0 + 1e-12, 1.5])
@pytest.mark.parametrize("law", ["algebraic", "exponential"])
def test_interaction_sign_and_energies(alpha, law):
    b = graph()
    k = as_real([[alpha]])
    f = exact_force(b.q, b.edges, k, law)
    expected = -gradient(lambda q: exact_potential(q, b.edges, k, law), b.q)
    torch.testing.assert_close(f, expected, atol=1e-12, rtol=1e-12)
    assert (b.q * f).sum() < 0
    assert f.sum(1).norm() < 1e-12
    assert angular(b.q, f).abs().max() < 1e-12
    zero = torch.zeros_like(b.q)
    assert exact_force(zero, b.edges, k, law).abs().max() == 0
    assert exact_potential(zero, b.edges, k, law).abs().max() == 0


def test_log_law_context_derivative_at_removable_singularity():
    b = graph()
    k = as_real([[1]]).requires_grad_()
    (dk,) = torch.autograd.grad(exact_potential(b.q, b.edges, k), k)
    eps = 1e-5
    fd = (exact_potential(b.q, b.edges, k + eps) - exact_potential(b.q, b.edges, k - eps)) / (
        2 * eps
    )
    torch.testing.assert_close(dk[:, 0], fd, atol=1e-9, rtol=1e-9)
    assert dk.item() < -0.01
