"""Check transfer on smoke data only. Keep geometric guarantees separate from learned skill."""

import numpy as np
import pytest
import torch

from blackstar.composition.physics_data import decode_array
from blackstar.geometry.data import starts
from blackstar.geometry.measure import transformations
from blackstar.jepa import transfer_score
from blackstar.jepa.design import Study
from blackstar.jepa.training import Run, expand_shuffle, lags
from blackstar.jepa.transfer import Edges, view
from blackstar.jepa.transfer_data import separation
from blackstar.jepa.transfer_score import Grader, infer
from examples.regrade_physics import graph
from examples.review_jepa import verify_clock
from examples.transfer_jepa_probes import predict


@pytest.fixture(scope="module")
def run():
    return Run(Study("transfer"), "smoke")


@pytest.mark.parametrize("system", ("duffing", "damped", "driven", "graph"))
def test_force_or_balance_and_no_future_path(run, system, monkeypatch):
    data = run.datasets[system][0]
    idx = [2, 5, 7]
    model = run.model(system + "-joint", None)
    net = model.backbone
    base = data.base(net, idx)
    spec = run.plan["systems"][system]
    horizons = spec["horizons"]
    current, c, future, _ = data.pair(idx, horizons)
    pred = model.predict(current, lags(spec, horizons), c)
    if system in ("duffing", "graph"):
        if system == "graph":
            actual = net(data.start[idx], data.batch.edges[idx], data.alpha[idx])
        else:
            actual = net.force(data.start[idx, :1])
        expected = (actual - data.force[idx]).square().mean()
        assert torch.equal(expected, base)
    else:
        assert torch.equal(current[0], net.inputs(data.time[idx], data.start[idx]))
        for j, step in enumerate(horizons):
            expected = net.inputs(data.time[idx] + data.h * step, data.states[idx, step])
            assert torch.equal(future[0][:, j], expected)
    target = model.targets(future)
    assert pred.shape == target.shape and not target.requires_grad
    loss = model.loss(current, lags(spec, horizons), future, context=c)
    aux = torch.autograd.grad(loss, tuple(view(net).parameters()), retain_graph=True)
    assert all(g.isfinite().all() and g.norm() > 0 for g in aux)
    (base + loss * model.config.weight).backward()
    assert all(p.grad is None or p.grad.isfinite().all() for p in model.parameters())
    # Overwrite every stored observation, including time zero. Context uses descriptors.
    monkeypatch.setattr(data, "states", data.states + 2)
    x, ctx, other, _ = data.pair(idx, horizons)
    assert torch.equal(pred, model.predict(x, lags(spec, horizons), ctx))
    assert not torch.equal(target, model.targets(other))


def test_pair_features_respect_all_isometries_and_relabeling(run):
    data = run.datasets["graph"][0]

    def scalars(g):
        pairs = Edges(g.mass, g.edges, data.alpha)
        (u,), ctx = pairs.context(g.q, g.p)
        # Match unordered edges by the invariant squared separation.
        values = torch.cat([u, ctx], -1).view(len(g.q), -1, 6)
        return values.gather(1, values[:, :, 0].argsort(1).unsqueeze(-1).expand_as(values))

    g = data.batch
    base = scalars(g)
    for action, order in transformations(g.q.size(1)).values():
        torch.testing.assert_close(
            scalars(g.transform(action, order)), base, atol=2e-15, rtol=1e-14
        )
    for bad in (g.edges.tril(), torch.zeros_like(g.edges)):
        with pytest.raises(ValueError):
            Edges(g.mass, bad, data.alpha)
    assert expand_shuffle([2, 0, 1], 9).tolist() == [6, 7, 8, 0, 1, 2, 3, 4, 5]


@pytest.mark.parametrize("system", ("duffing", "damped", "driven", "graph"))
def test_independent_oracle_and_physical_controls(run, system):
    rows = run.study.data("smoke", "inputs")[system]["scale"]
    ref = run.study.data("smoke", "reference")[system]["scale"]
    scores = {}
    for method in transfer_score.controls(system):
        raw = infer(run.plan, "smoke", system, rows, None, method)
        metrics, _ = Grader(run, system, None, method).grade(rows, ref, raw)
        p, y = (decode_array(x).numpy() for x in (raw["path"], ref))
        independent = (
            graph(p, y, rows) if system == "graph" else verify_clock(p, y, rows, system, 0.1)
        )
        for key, a in independent.items():
            np.testing.assert_allclose(a, metrics[key].numpy(), rtol=1e-10, atol=1e-11)
        scores[method] = metrics["state_nrmse"].mean()
        if system == "graph":
            for law in ("momentum", "angular_momentum"):
                assert metrics["sentinel_" + law + "_verified"].all()
        if system in ("damped", "driven"):
            assert "symplectic_defect" not in metrics
            assert metrics["sentinel_energy_verified"].all()
            assert metrics["reference_work_balance_mae"].max() < 0.01
    assert scores["half"] < scores["law" if system == "graph" else "rk4"]


@pytest.mark.parametrize("system", ("damped", "driven"))
def test_time_shift_exclusion(run, system):
    rows = run.development[system]["train"]["inputs"]
    assert separation(system, rows) > 1e-10
    with pytest.raises(ValueError, match="orbit"):
        separation(system, [*rows, rows[0]])


@pytest.mark.parametrize("source", ("harmonic", "flow"))
def test_zero_update_uses_no_system_label(run, source):
    h = Run(Study("harmonic"), "smoke")
    model = h.model(source + "-base", None)
    rows = run.development["driven"]["train"]["inputs"]
    t, z = starts("driven", rows, 4)
    _, other = starts("damped", rows, 4)
    assert t.norm() > 0 and torch.equal(z, other)
    assert predict(source, model, z, 0.1, 10) == predict(source, model, other, 0.1, 10)
