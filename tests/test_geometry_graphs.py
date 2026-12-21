"""Architectural fixtures use fixed synthetic states, never study partitions."""

import math

import pytest
import torch

from blackstar.geometry import Euclidean, rotation
from blackstar.geometry.graphs import (
    GRAPH_METHODS,
    ConservativeGraph,
    EquivariantGraph,
    build_graph,
    predict,
)
from blackstar.geometry.maps import map_diagnostics, symplectic_defect
from blackstar.geometry.particles import (
    Particles,
    angular,
    complete,
    kick_drift_kick,
    spring_energy,
    spring_force,
)
from blackstar.sentinel_v3.types import Outcome

D = torch.float64


def batch(n, d, *, source=False):
    g = torch.Generator().manual_seed(829)
    q, p, v = torch.randn(3, 2, n, d, generator=g, dtype=D)
    a = torch.rand(2, n, n, generator=g, dtype=D).triu(1)
    a[:, 0, -1] = 0.25
    masses = 1 + torch.rand(2, n, 1, generator=g, dtype=D)
    return Particles(q, p, masses, a + a.mT, v if source else None)


def action(d, reflect):
    r = rotation(torch.tensor(0.77, dtype=D), torch.arange(3, dtype=D) if d == 3 else None)
    if reflect:
        r[0].neg_()
    return Euclidean(r, torch.arange(1, d + 1, dtype=D))


@pytest.mark.parametrize("d", [2, 3])
@pytest.mark.parametrize("n", [2, 5, 8])
@pytest.mark.parametrize("reflect", [False, True])
@pytest.mark.parametrize("model_type", [ConservativeGraph, EquivariantGraph])
def test_coupled_transformation(d, n, reflect, model_type):
    torch.manual_seed(4391)
    model = model_type().double()
    original = batch(n, d, source=True)
    motion = action(d, reflect)
    order = torch.arange(n).roll(1)
    changed = original.transform(motion, order)
    with torch.no_grad():
        expected = motion.vectors(original.force(model)[:, order])
        defect = (changed.force(model) - expected).norm() / expected.norm()
        assert defect < 1e-10
        torch.testing.assert_close(
            changed.p / changed.mass, motion.vectors((original.p / original.mass)[:, order])
        )
        if model_type is ConservativeGraph:
            torch.testing.assert_close(
                model.potential(original.q, original.edges),
                model.potential(changed.q, changed.edges),
                atol=1e-12,
                rtol=1e-12,
            )
        # Leaving external forcing in the original frame is a measurable error.
        broken = model(changed.q, changed.edges) + original.source[:, order]
        assert (expected - broken).norm() > 1e-2
        if n > 2:
            broken = model(changed.q, original.edges) + changed.source
            assert (expected - broken).norm() > 1e-5


@pytest.mark.parametrize("method", GRAPH_METHODS)
def test_force_training_step(method):
    torch.manual_seed(42)
    model = build_graph(method)
    q = batch(5, 2).q.float()
    assert 500 <= sum(p.numel() for p in model.parameters()) <= 10000
    loss = (predict(model, q) - spring_force(q)).square().mean()
    loss.backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())
    assert any(p.grad.norm() > 1e-6 for p in model.parameters())


def test_conservative_gradient_independent_central_difference():
    torch.manual_seed(839)
    m = ConservativeGraph().double()
    x = batch(5, 3)
    force = x.force(m)
    eps = 1e-5
    for delta in torch.eye(x.q.numel(), dtype=D).reshape(-1, *x.q.shape):
        left = m.potential(x.q - eps * delta, x.edges).sum()
        right = m.potential(x.q + eps * delta, x.edges).sum()
        torch.testing.assert_close(
            (force * delta).sum(), (left - right) / (2 * eps), atol=1e-8, rtol=1e-8
        )
    with torch.no_grad():
        torch.testing.assert_close(x.force(m), force)
    with torch.inference_mode(), pytest.raises(ValueError):
        x.force(m)


def test_balance_and_canonical_jacobian_distinguish_models():
    x = batch(5, 2)
    for kind, conservative in [("potential", True), ("pairwise", True), ("equivariant", False)]:
        torch.manual_seed(4223)
        m = build_graph(kind).double()
        z = torch.cat([x.q.flatten(1), x.p.flatten(1)], -1)

        def step(state, m=m):
            q, p = state.reshape(2, 2, 5, 2).unbind(1)
            return torch.cat([v.flatten(1) for v in kick_drift_kick(m, q, p, x.mass, 0.08)], -1)

        checks = map_diagnostics(step, z, autonomous_reversible_system=True)
        assert checks["reversibility_rmse"].max() < 1e-13
        force = m(x.q)
        errors = [
            checks["symplectic_defect"].max(),
            force.sum(1).norm(),
            angular(x.q, force).norm(),
        ]
        if conservative:
            assert max(errors) < 1e-11
            new = step(z).reshape(2, 2, 5, 2)
            torch.testing.assert_close(new[:, 1].sum(1), x.p.sum(1))
            torch.testing.assert_close(angular(*new.unbind(1)), angular(x.q, x.p))
        else:
            assert min(errors) > 1e-7


def test_two_body_sign_masses_and_torque():
    q = torch.tensor([[[0.0, 0.0], [3.0, 4.0]]], dtype=D, requires_grad=True)
    f = spring_force(q)
    torch.testing.assert_close(f[0, 0], 2.9 * q[0, 1])
    torch.testing.assert_close(-torch.autograd.grad(spring_energy(q).sum(), q)[0], f)
    x = Particles(q, q.detach() * 0, torch.tensor([[[1.0], [2.0]]], dtype=D), complete(q))
    acc = f / x.mass
    assert acc.sum(1).norm() > 1
    torch.testing.assert_close(acc[:, 0], -2 * acc[:, 1])
    assert x.isolated_claim("momentum", [[0.0, 0.0], [0.0, 0.0]]).outcome == Outcome.VERIFIED
    assert x.isolated_claim("mass", [0, 1]).outcome == Outcome.UNSUPPORTED
    assert (
        batch(3, 2, source=True).isolated_claim("angular_momentum", [0.0, 0.0]).outcome
        == Outcome.ASSUMPTION_DEPENDENT
    )


def test_scope_and_invalid_labels():
    x = batch(4, 2)
    for edges in [
        x.edges + torch.eye(4),
        -x.edges,
        x.edges.triu(),
        x.edges[:1],
        x.edges.float(),
    ]:
        with pytest.raises(ValueError):
            EquivariantGraph().double()(x.q, edges)
    for override in ({"mass": -x.mass}, {"boundary": "fixed"}, {"source": x.q * math.nan}):
        with pytest.raises(ValueError):
            Particles(**{**vars(x), **override})
    with pytest.raises(ValueError):
        x.transform(action(2, True), torch.tensor([1, 0, 1, 2]))
    with pytest.raises(ValueError):
        symplectic_defect(torch.eye(3))
    with pytest.raises(ValueError):
        map_diagnostics(lambda z: z, x.p.flatten(1), autonomous_reversible_system=False)


def test_volume_preservation_does_not_imply_symplecticity():
    j = torch.diag(torch.tensor([2.0, 0.5, 1.0, 1.0], dtype=D))
    assert j.det() == 1
    assert symplectic_defect(j) > 0.1
