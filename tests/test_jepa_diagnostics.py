import pytest
import torch
from torch import nn

from blackstar.jepa.auxiliary import unit
from blackstar.jepa.diagnostics import LinearProbes, covariance, gradients, labels


def orbit():
    phase = torch.tensor([0.75, 0.32, -0.75, -0.32], dtype=torch.double)
    points = torch.stack((phase, phase.roll(-1)), 1)
    r = torch.arange(1, 9, dtype=torch.double).repeat_interleave(4)[:, None]
    return points.repeat(8, 1) * r, r


def test_invariant_features_can_have_rank_and_drop_all_phase():
    z, r = orbit()
    c = covariance(torch.cat((r, r * r, r**3), 1), 4)
    assert c["effective_rank"] > 1 and c["phase_blind"] and not c["collapsed"]
    assert covariance(z, 4)["effective_rank"] == pytest.approx(2)
    assert covariance(z, 4)["within_orbit_fraction"] == pytest.approx(1)
    assert not covariance(z, 4)["phase_blind"]
    assert covariance(r.expand(-1, 5), 4)["offdiag_corr_rms"] == pytest.approx(1)
    assert covariance(unit(r.expand(-1, 5)), 4)["collapsed"]


def test_constant_zero_and_bad_group_diagnostics():
    for t in [torch.zeros(8, 1), torch.ones(4, 5)]:
        d = covariance(t, 4)
        assert d["collapsed"] and d["phase_blind"] and d["effective_rank"] == 0
    for t in [torch.ones(5, 3), torch.ones(8), torch.full((4, 4), float("inf"))]:
        with pytest.raises(ValueError):
            covariance(t, 4)
    with pytest.raises(ValueError):
        labels(torch.zeros(4, 2), None)


def test_probes_never_fit_test_data_or_reward_missing_angles():
    z, r = orbit()
    label = labels(z, r)
    test = labels(z * 3, r)
    rich = LinearProbes(z, label)
    good = rich.measure(z * 3, test)
    assert good["probe_phase_chord"].max() < 1e-12
    assert good["probe_quadrant"].min() == 1
    poor = LinearProbes(r, label).measure(r, label)
    assert poor["probe_phase_chord"].min() == 4
    assert poor["probe_phase_coverage"].sum() == poor["probe_quadrant"].sum() == 0
    assert poor["probe_stiffness_mae"].mean() < 0.01
    bad = rich.measure(z * 3, dict(test, phase=-test["phase"]))
    assert bad["probe_phase_chord"].min().item() == pytest.approx(4)


def test_gradient_measurement_matches_analytic_conflict_without_mutations():
    m = nn.Linear(4, 1)
    a = m(torch.ones(1, 4)).sum()
    d = gradients(a, -5 * a, m, 0.1)
    assert d["cosine"] == pytest.approx(-1)
    assert d["weighted_norm"] == pytest.approx(0.5 * d["primary_norm"])
    assert gradients(a, 0 * a, m, 0.1)["cosine"] is None
    assert all(t.grad is None for t in m.parameters())
    a.backward()
    assert torch.equal(m.weight.grad, torch.ones_like(m.weight))
