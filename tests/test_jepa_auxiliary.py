"""Gradient paths, phase sensitivity, stale targets and opt-out semantics."""

from copy import deepcopy

import pytest
import torch
from torch import nn

from blackstar.architectures import LatentFlow
from blackstar.jepa import Auxiliary, attach, distance, present


def build(mode="joint", **kwargs):
    torch.manual_seed(112)
    return attach(
        LatentFlow(latent=7).double(),
        lambda m: m.encoder,
        Auxiliary(0.02, mode, **kwargs),
        dim=7,
        observed=2,
        seed=78,
    )


def data():
    states = torch.randn(5, 4, 2, dtype=torch.double, requires_grad=True)
    return states, torch.tensor([0.25, 0.75, 1.0])


@pytest.mark.parametrize("disabled", [None, Auxiliary(), Auxiliary(0, "detached")])
def test_no_parameters_no_forward_difference_no_rng_change(disabled):
    b = LatentFlow()
    x = torch.randn(3, 2)
    expected = deepcopy(b.state_dict())
    rng = torch.get_rng_state()
    m = attach(b, lambda m: m.encoder, disabled)
    assert b is m and torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(m(x, 0.1, 3), b(x, 0.1, 3))
    assert all(torch.equal(t, expected[k]) for k, t in m.state_dict().items())


def test_head_seed_and_storage():
    torch.manual_seed(72)
    b = LatentFlow(latent=7)
    rng = torch.get_rng_state()
    m = attach(b, lambda m: m.encoder, Auxiliary(0.01), dim=7)
    assert torch.equal(torch.get_rng_state(), rng)
    assert set(m.backbone.state_dict()) == {
        k.removeprefix("backbone.") for k in m.state_dict() if k.startswith("backbone.")
    }
    assert not set(m.encoder.parameters()) & set(m.target.parameters())
    x = torch.randn(4, 2)
    assert torch.equal(m(x, 0.1, 3), b(x, 0.1, 3))


@pytest.mark.parametrize("decay", [None, 0, 0.8])
@pytest.mark.parametrize("mode", ["joint", "shuffled", "detached", "observable"])
def test_gradient_routes(mode, decay):
    m = build(mode, decay=decay)
    s, h = data()
    before = deepcopy(m.state_dict())
    loss = m.loss(
        (present(s, 0),),
        h,
        (s[:, 1:],),
        shuffle=torch.tensor([1, 2, 3, 4, 0]) if mode == "shuffled" else None,
        observations=s[:, 1:] if mode == "observable" else None,
    )
    assert 0 < loss < 4
    loss.backward()
    for p in m.predictor.parameters():
        assert torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    assert all(p.grad is None for p in m.backbone.flow.parameters())
    if mode == "detached":
        assert s.grad is None and all(p.grad is None for p in m.encoder.parameters())
    else:
        assert s.grad[:, 0].norm() > 0 and s.grad[:, 1:].count_nonzero() == 0
        assert all(
            torch.isfinite(p.grad).all() and p.grad.norm() > 0 for p in m.encoder.parameters()
        )
    if mode == "observable" or decay is None:
        assert m.target is None
    else:
        assert not m.train().target.training
        assert all(p.grad is None and not p.requires_grad for p in m.target.parameters())
    assert all(torch.equal(t, before[k]) for k, t in m.state_dict().items())


def test_causal_prefix_with_nonfinite_future():
    z, h = data()
    m = build()
    a = m.predict((present(z, 1),), h)
    x = z.detach().clone()
    x[:, 2:] = torch.nan
    assert torch.equal(a, m.predict((present(x, 1),), h))
    a.sum().backward()
    assert z.grad[:, 2:].count_nonzero() == 0
    for i in (-1, 4, True):
        with pytest.raises(ValueError):
            present(z, i)
    for v in (
        torch.tensor([0]),
        torch.tensor([float("nan")]),
        torch.tensor([]),
        torch.ones(1, 1),
    ):
        with pytest.raises(ValueError):
            m.predict((z[:, 0],), v)


def test_independent_ema_and_resume():
    m = build(decay=0.9)
    initial = deepcopy(m.encoder.state_dict())
    with torch.no_grad():
        for p in m.encoder.parameters():
            p.add_(1)
    assert all(torch.equal(t, initial[k]) for k, t in m.target.state_dict().items())
    m.update_target()
    copy = build(decay=0.9)
    copy.load_state_dict(m.state_dict(), strict=True)
    for k, t in copy.target.state_dict().items():
        torch.testing.assert_close(t, initial[k] + 0.1)
    for model in (m, copy):
        model.update_target()
    for k, t in m.target.state_dict().items():
        assert torch.equal(copy.target.state_dict()[k], t)
        torch.testing.assert_close(t, initial[k] + 0.19)


def test_detached_head_clipping_never_rescales_backbone():
    m = build("detached")
    vanilla = deepcopy(m.backbone)
    for p in (*m.backbone.parameters(), *vanilla.parameters()):
        p.grad = torch.ones_like(p)
    for p in m.predictor.parameters():
        p.grad = torch.full_like(p, 1e8)
    nn.utils.clip_grad_norm_(vanilla.parameters(), 1)
    m.clip_gradients(1.0)
    for p, q in zip(vanilla.parameters(), m.backbone.parameters(), strict=True):
        assert torch.equal(p.grad, q.grad)


def test_observable_head_uses_fixed_isometry():
    m = build("observable")
    assert not m.basis.requires_grad
    torch.testing.assert_close(m.basis.T @ m.basis, torch.eye(3, dtype=torch.double))
    assert (m.basis[:, 0] != 0).all()
    assert sum(p.numel() for p in m.parameters() if p.requires_grad) == sum(
        p.numel() for p in build().parameters() if p.requires_grad
    )
    s, _ = data()
    expected = torch.cat((s, torch.ones_like(s[:, :, :1])), 2)
    torch.testing.assert_close(m.targets((), s) @ m.basis, expected)


@pytest.mark.parametrize(
    "shuffle", [None, torch.arange(5), torch.tensor([1, 2, 3, 4, 1]), torch.zeros(2)]
)
def test_shuffled_only_permits_derangements(shuffle):
    m = build("shuffled")
    s, h = data()
    with pytest.raises(ValueError):
        m.loss((s[:, 0],), h, (s[:, 1:],), shuffle=shuffle)


def test_target_cannot_receive_gradients_and_zero_codes_are_finite():
    p = torch.zeros(3, 2, 5, requires_grad=True)
    y = torch.zeros_like(p, requires_grad=True)
    assert distance(p, y).sum() == 0
    distance(p, y + 1).mean().backward()
    assert y.grad is None and torch.isfinite(p.grad).all()
    with pytest.raises(ValueError):
        distance(p, y[:1])


@pytest.mark.parametrize(
    "settings",
    [
        {"weight": -1},
        {"weight": float("inf")},
        {"weight": True},
        {"mode": "unknown"},
        {"decay": 1.0},
        {"decay": float("nan")},
        {"width": 0},
    ],
)
def test_invalid_configuration(settings):
    with pytest.raises(ValueError):
        Auxiliary(**settings)


def test_reject_unshared_or_stateful_view():
    for a in (
        nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4)),
        nn.Sequential(nn.Linear(2, 4), nn.Dropout()),
    ):
        with pytest.raises(ValueError):
            attach(a, lambda b: b, Auxiliary(0.1), dim=4)
    with pytest.raises(ValueError):
        attach(nn.Linear(2, 4), lambda b: nn.Linear(2, 4), Auxiliary(0.1), dim=4)
