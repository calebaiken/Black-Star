from pathlib import Path

import numpy as np
import pytest
import torch

from blackstar.autonomy.fields import Episode, Field, combine, context, library
from blackstar.autonomy.identification import from_history, identify
from blackstar.autonomy.laws_data import block
from blackstar.autonomy.laws_score import twin_floor
from blackstar.autonomy.rollout import Frozen, forecast, true_force, true_potential
from blackstar.composition.physics_data import decode_array
from blackstar.geometry.records import read
from blackstar.mechanics import gradient

PLAN = read(Path("configs/autonomy_laws.json"))


@pytest.fixture(scope="module", params=["clock", "graph"])
def episode(request):
    system = request.param
    public, target, audit, _ = block(
        PLAN, "smoke", system, np.random.default_rng(12739), "id", 3, set()
    )
    return system, Episode.decode(public, system), target, audit


def test_conditioning_and_exact_recovery(episode):
    system, batch, ref, audit = episode
    cfg = PLAN[system]
    first = from_history(batch, 1, cfg["spacing"])
    assert (first.rank == 1).all() and not first.compatible.any()
    complete = from_history(batch, 9, cfg["spacing"])
    assert list(complete.family) == ref["names"]
    assert complete.compatible.all()
    true = decode_array(ref["coefficients"])
    torch.testing.assert_close(
        complete.coefficients, true[:, : complete.coefficients.size(1)], atol=1e-8, rtol=1e-8
    )
    assert audit["twin_roundoff_max"] < 1e-12 and audit["tightening_max"] < 1e-7
    n = ref["twins"]
    assert torch.equal(batch.history[::n, 0].repeat_interleave(n, 0), batch.history[:, 0])
    assert torch.equal(batch.probes[::n].repeat_interleave(n, 0), batch.probes)
    values = decode_array(ref["forces"])
    floor = twin_floor(values, n)
    assert floor.mean() > 0
    f = combine(library(batch.probes, batch.edges), first.coefficients)
    assert (f - values).square().mean() >= floor.mean() - 1e-12


@pytest.mark.parametrize("panel", ["noise", "novel", "large"])
@pytest.mark.parametrize("system", ["clock", "graph"])
def test_reference_force_convergence_and_outside_library(panel, system):
    inputs, ref, checks, _ = block(
        PLAN, "smoke", system, np.random.default_rng(74219), panel, 3, set()
    )
    theta = decode_array(ref["coefficients"])
    batch = Episode.decode(inputs, system)
    x = batch.probes
    force = true_force(x, batch.edges, theta)
    from_energy = -gradient(lambda z: true_potential(z, batch.edges, theta), x)
    if system == "clock":
        from_energy = from_energy[..., 0] + combine(library(x)[..., 2:], theta[:, 2:4])
    torch.testing.assert_close(force, from_energy, atol=1e-11, rtol=1e-11)
    torch.testing.assert_close(force, decode_array(ref["forces"]), atol=1e-11, rtol=1e-11)
    if panel in ("noise", "novel"):
        assert not from_history(batch, 9, PLAN[system]["spacing"]).compatible.any()
    coarse = forecast(Frozen(batch, PLAN[system], "known", oracle=theta), 8, PLAN)
    assert not any(coarse["failed"])
    target = decode_array(ref["states"])
    err = (decode_array(coarse["states"]) - target).abs().max()
    refined = forecast(
        Frozen(batch, {**PLAN[system], "dt": PLAN[system]["dt"] / 2}, "known", oracle=theta),
        16,
        PLAN,
    )
    err2 = (decode_array(refined["states"])[:, ::2] - target).abs().max()
    assert err2 < 0.4 * err
    if system == "graph":
        assert decode_array(coarse["equivariance"]).max() < 1e-11
        assert decode_array(coarse["jacobian"]).max() < 1e-8
    else:
        assert checks.get("harmonic_max", 0) < 1e-10


def test_gradient_routes_and_history_causality(episode):
    system, batch, _, _ = episode
    torch.manual_seed(347)
    changed = Episode(batch.history.clone(), batch.probes, batch.edges, batch.mass)
    changed.history[:, 1:] *= 1.25
    codes = {}
    for name in PLAN["models"][system]:
        torch.manual_seed(347)
        net = Field(PLAN, system, name).double()
        pred = net(batch)
        assert torch.isfinite(pred).all()
        pred.square().mean().backward()
        assert all(p.grad is None or p.grad.isfinite().all() for p in net.parameters())
        assert all(p.grad is not None for p in net.encoder.parameters())
        codes[name] = net.state_dict()
        if name == "initial":
            assert torch.equal(pred, net(changed))
        else:
            assert not torch.equal(pred, net(changed))
        if system == "graph" and name != "direct":
            with torch.no_grad():
                field = Frozen(batch, PLAN[system], name, net)
                _, defect = field.symmetry(pred)
                assert defect.max() < 1e-11
                assert pred.sum(2).abs().max() < 1e-12
    for k, v in codes["basis"].items():
        assert torch.equal(v, codes["initial"][k])


def test_invalid_and_nonidentifiable_data(episode):
    system, batch, ref, _ = episode
    with pytest.raises(ValueError):
        Episode.decode({"answer": ref}, system)
    with pytest.raises(ValueError):
        from_history(batch, 10, 0.1)
    with pytest.raises(ValueError):
        Frozen(batch, PLAN[system], "sparse9", oracle=decode_array(ref["coefficients"]))
    if system == "clock":
        zeros = torch.zeros(3, 9, 3, dtype=torch.double)
        fit = identify("clock", library(zeros), zeros[..., 0])
        assert (fit.rank < 4).all() and not fit.compatible.any()
    else:
        with pytest.raises(ValueError):
            context(Episode(batch.history * 0, batch.probes, batch.edges, batch.mass))


def test_sparse_mismatched_measurements_rejected():
    with pytest.raises(ValueError):
        identify("clock", torch.ones(9, 2, 3), torch.ones(9, 2))
