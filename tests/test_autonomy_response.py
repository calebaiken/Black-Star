"""Disambiguation must use the measured history, independent of all query labels."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from blackstar.autonomy.fields import Episode, context
from blackstar.autonomy.laws_data import block
from blackstar.autonomy.response import Response, ResponseTask, project, trend
from blackstar.autonomy.response_score import distinguish
from blackstar.composition.physics_data import decode_array
from blackstar.geometry.records import read
from blackstar.mechanics import gradient
from examples.contrast_autonomy_twins import split

PLAN = read(Path("configs/autonomy_response.json"))


@pytest.fixture(scope="module")
def sample():
    return block(PLAN, "smoke", "graph", np.random.default_rng(9411846), "id", 4, set())[:2]


@pytest.mark.parametrize("kind", PLAN["models"]["graph"])
def test_conditions_retain_equivariance_and_gradient(sample, kind):
    x = Episode.decode(sample[0], "graph")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(11)
        m = Response(PLAN, kind).double()
    coefficients = m.encode(x)
    assert torch.equal(coefficients, m.encode(replace(x, probes=x.probes * 10)))
    force = m(x)
    torch.testing.assert_close(
        force, -gradient(lambda t: m.potential(coefficients, t, x.edges), x.probes)
    )
    torch.testing.assert_close(
        force.sum(2), torch.zeros_like(force[:, :, 0]), atol=1e-12, rtol=0
    )
    rot = force.new_tensor([[0.0, 1.0], [1.0, 0.0]])
    order = torch.tensor([3, 2, 1, 4, 0])
    transformed = x.transform(rot, force.new_tensor([1.0, -2.0]), order)
    torch.testing.assert_close(m(transformed), force[:, :, order] @ rot.T, atol=1e-11, rtol=0)
    if kind in ("basis", "weighted"):
        assert torch.equal(force, m.network(x))
    if kind in ("anchor", "snapshot", "trend"):
        initial = m.force(coefficients, x.history[:, :1, :, :2], x.edges)
        torch.testing.assert_close(initial, x.history[:, :1, :, 4:], atol=2e-14, rtol=0)
    if kind == "snapshot":
        assert torch.equal(force[::2], force[1::2])
    force.square().mean().backward()
    assert all(t.grad.isfinite().all() for t in m.parameters())


def test_trend_measures_an_affine_slope_but_not_a_general_law(sample):
    x = Episode.decode(sample[0], "graph")
    s, g = context(x)[:, :2].T
    a = trend(x, s, g, g.abs(), 0.0)
    b = decode_array(sample[1]["coefficients"])[:, 1]
    # Both constant cases and the affine core. The fourth case is screened.
    kept = (torch.arange(len(s)) % 4) != 3
    torch.testing.assert_close(a[kept], (s * b / g.abs())[kept], atol=1e-12, rtol=0)
    assert a[~kept].abs().min() > 1e-3
    repeated = replace(x, history=x.history[:, :1].expand_as(x.history))
    assert trend(repeated, s, g, g.abs(), 1e-8).abs().max() < 1e-15


def test_projection_imposes_a_scalar_but_leaves_two_directions(sample):
    x = Episode.decode(sample[0], "graph")
    s, g = context(x)[:, :2].T
    z = torch.zeros((len(s), 3), dtype=s.dtype)
    values = project(z, s, g)
    same = project(torch.stack([s, -torch.ones_like(s), 0 * s], 1), s, g)
    torch.testing.assert_close(project(values, s, g), values)
    torch.testing.assert_close(values[:, 0] + s * values[:, 1] + values[:, 2] / (1 + s), g)
    assert (same - values).norm(dim=1).min() > 1.0


def test_weights_depend_only_on_the_initial_frame(sample):
    block = {"inputs": sample[0], "forces": sample[1]["forces"]}
    source = {"graph": {"train": block, "validation": block}}
    task = ResponseTask(PLAN, "smoke", "graph_weighted", 1900, source, None, None)
    assert torch.equal(task.factor[::2], task.factor[1::2])
    assert task.factor[2::4].min() > task.factor[::4].max()
    m = Response(PLAN, "weighted").double()
    idx = list(range(len(task.factor)))
    value, n = task.loss(m, idx, 1)
    err = (m(task.train) - task.targets).square().flatten(1).mean(1)
    torch.testing.assert_close(value, (err * task.factor.square()).mean())
    assert n == task.targets.numel()


def test_distinguishing_skill_independent_projection(sample):
    f = decode_array(sample[1]["forces"])
    p = 0.9 * f.flip(0) + 1.2
    truth = split(f.numpy().reshape(len(f) // 2, 2, -1), p.numpy().reshape(len(f) // 2, 2, -1))
    for k, v in distinguish(f, p).items():
        np.testing.assert_allclose(v.numpy(), truth[k].repeat(2), rtol=1e-11)
    with pytest.raises(ArithmeticError):
        distinguish(torch.zeros_like(f), p)
    with pytest.raises(ValueError):
        distinguish(f[:-1], p)
