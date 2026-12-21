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


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("field", ["directed", "conservative", "exact"])
def test_weighted_step_transforms_both_kicks_and_both_edge_ends(dim, field):
    torch.manual_seed(419)
    x = batch(5, dim, source=True)
    order = torch.tensor([2, 0, 3, 1, 4])
    motion = action(dim, True)
    model = {
        "directed": EquivariantGraph().double(),
        "conservative": ConservativeGraph().double(),
        "exact": spring_force,
    }[field]
    with torch.no_grad():
        actual = x.transform(motion, order).advance(model, 0.08)
        step = x.advance(model, 0.08)
        expected = step.transform(motion, order)
        for attr in ("q", "p", "mass", "source", "edges"):
            torch.testing.assert_close(
                getattr(actual, attr), getattr(expected, attr), atol=1e-12, rtol=1e-12
            )
        recovered = step.advance(model, -0.08)
        torch.testing.assert_close(recovered.q, x.q, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(recovered.p, x.p, atol=1e-12, rtol=1e-12)
        if field != "directed":
            impulse = (step.p - x.p).sum(1)
            torch.testing.assert_close(impulse, 0.08 * x.source.sum(1), atol=1e-12, rtol=1e-12)


def test_zero_edges_reduce_to_exact_constant_acceleration():
    x = batch(4, 3, source=True)
    y = Particles(x.q, x.p, x.mass, torch.zeros_like(x.edges), x.source)
    h = 0.3
    moved = y.advance(spring_force, h)
    torch.testing.assert_close(moved.p, x.p + h * x.source)
    torch.testing.assert_close(moved.q, x.q + (h * x.p + 0.5 * h * h * x.source) / x.mass)


def test_reject_silent_broadcast_and_nonphysical_kicks():
    x = batch(3, 2)
    for h in [None, True, math.inf, math.nan]:
        with pytest.raises(ValueError):
            x.advance(spring_force, h)
    for mass in (x.mass[:, 0], x.mass * 0, x.mass * -1):
        with pytest.raises(ValueError):
            kick_drift_kick(spring_force, x.q, x.p, mass, 0.1)
    with pytest.raises(ValueError):
        kick_drift_kick(lambda q: q[:, :1], x.q, x.p, x.mass, 0.1)
    for field in (spring_force, spring_energy):
        with pytest.raises(ValueError):
            field(x.q, x.edges.tril())


def test_planar_study_rejects_ignored_edges_sources_and_dimensions():
    from blackstar.geometry.measure import particle_map, symmetry
    from blackstar.geometry.reference import particle_path

    weighted = batch(4, 2)
    other = batch(4, 3)
    spatial = Particles(other.q, other.p, other.mass, complete(other.q))
    sourced = Particles(weighted.q, weighted.p, weighted.mass, complete(weighted.q), weighted.p)
    for x in (weighted, spatial, sourced):
        with pytest.raises(ValueError, match="study requires"):
            symmetry(x, None, 0.1)
        with pytest.raises(ValueError, match="study requires"):
            particle_path(x, spring_force, 0.1, 2)
        with pytest.raises(ValueError, match="study requires"):
            particle_map(x, spring_force, 0.1)
    planar = Particles(weighted.q, weighted.p, weighted.mass, complete(weighted.q))
    with pytest.raises(ValueError):
        particle_map(planar, spring_force, 0.1, substeps=0)
    with pytest.raises(ValueError):
        particle_path(planar, spring_force, 0.1, 0)
    step = particle_map(planar, spring_force, 0.1)
    with pytest.raises(ValueError):
        step(torch.zeros(1, 16, dtype=D))
