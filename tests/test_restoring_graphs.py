import pytest
import torch

from blackstar.composition.design import Study
from blackstar.composition.interactions import Interaction
from blackstar.composition.physics_data import graph_input
from blackstar.composition.restoring_data import historical_shapes, normalized
from blackstar.composition.restoring_tasks import FLOOR, OFFSET, Central, positive
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep
from blackstar.geometry.design import orbit
from blackstar.geometry.particles import angular

STUDY = Study("restoring")


def test_tangent_at_zero_matches_linear_offset():
    x = torch.zeros((), dtype=torch.float64, requires_grad=True)
    y = positive(x)
    assert y.item() == pytest.approx(OFFSET, abs=1e-15)
    assert torch.autograd.grad(y, x)[0].item() == pytest.approx(1.0, abs=1e-15)
    assert positive(torch.tensor(-1.0e3, dtype=torch.float64)) >= FLOOR


def test_affine_variants_and_dilation_virial():
    data = STUDY.data("smoke", "test")["graph"]["far"]
    batch, alpha = graph_input(data["inputs"][:1])
    q, a = batch.q, batch.edges
    original = Interaction("symmetric").double()
    for mode in ("signed", "offset", "positive", "clipped"):
        net = Central(mode).double()
        net.load_state_dict(original.state_dict())
        force = net(q, a, alpha)
        if mode == "signed":
            torch.testing.assert_close(force, original(q, a, alpha), rtol=0, atol=0)
        delta, c = net.pairs(q, a, alpha)
        torch.testing.assert_close((q * force).sum(), -(c * delta.square()).sum() / 2)
        torch.testing.assert_close(force.sum(1), torch.zeros_like(q[:, 0]))
        assert abs(angular(q, force).item()) < 1e-11
        if mode == "positive":
            assert (q * force).sum() < 0 and (c[..., 0] >= FLOOR * a).all()
        force.square().mean().backward()
        assert all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters())
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.readout[-1].bias.fill_(-1.0)
            updated = net(q, a, alpha)
            if mode == "clipped":
                assert not updated.any()
            elif mode in ("signed", "offset"):
                assert (q * updated).sum() > 0
            else:
                assert (q * updated).sum() < 0


def test_normalized_orbits_prevent_cross_scale_copies():
    assert normalized((12, 24, 36)) == normalized((3, 6, 9))
    prior = historical_shapes()
    keys = set()
    for stage in ("smoke", "pilot", "confirm"):
        for part in ("test", "development"):
            for section in STUDY.data(stage, part)["graph"].values():
                for row in section["inputs"]:
                    k = normalized(orbit(row))
                    assert k not in prior and k not in keys
                    keys.add(k)
    assert len(keys) == 1108


def test_restoring_sweep_and_sign_counterfactual(tmp_path):
    run = Run(STUDY, "smoke")
    fit, lock, raw, out = (tmp_path / k for k in ("train", "sealed", "raw", "out"))
    sweep(run, fit, interrupt=True)
    assert seal(run, fit, lock)["fits"] == 4
    score(Locked(run, fit, lock), raw)
    report = analyze(run, raw, lock, out)
    assert report["within_limit"]
    assert report["trajectories_excluding_aliases"] == 7 * 4 * 4
    assert len(report["primary"]) == 5
    assert report["pair_diagnostics"] == 4 * 4 * 4 * 7
