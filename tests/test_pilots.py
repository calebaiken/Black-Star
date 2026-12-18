import json
import math

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

from blackstar.benchmarks_v2 import lifetime, orbits, waveform
from blackstar.benchmarks_v2.pilots import CONFIG


@pytest.fixture
def cfg():
    return json.loads(CONFIG.read_text())


def test_bound_orbit_first_integral_and_separatrix():
    p, e = 11.0, 0.5
    L2, E2 = orbits.constants(p, e)
    for sign in (-1, 1):
        u = (1 + sign * e) / p
        assert (1 - 2 * u) * (1 + L2 * u**2) == pytest.approx(E2, abs=1e-14)
    for bad_p, bad_e in [(7, 0.5), (9, 0), (10, 1), (10, -0.1)]:
        with pytest.raises(ValueError):
            orbits.constants(bad_p, bad_e)


def test_orbit_advance_and_weak_limit():
    for p in (8, 27, 1e4):
        expected, _ = orbits.advance_integral(p, 0.6)
        coarse = orbits.advance_ode(p, 0.6, 1e-6)
        fine = orbits.advance_ode(p, 0.6, 1e-12)
        assert 6 * math.pi / p < expected
        assert fine["energy_squared_max_error"] < 1e-11
        assert (
            abs(fine["advance_rad"] - expected) < 5e-11 < abs(coarse["advance_rad"] - expected)
        )
    assert expected == pytest.approx(6 * math.pi / p, rel=5e-4)


def test_lifetime_gate_and_asimov_fit(cfg):
    cfg = cfg["lifetime"]
    edges = lifetime.bin_edges(cfg)
    b, tau = cfg["background_fraction"], cfg["tau_us"]
    p = lifetime.probabilities(edges, tau, b)
    assert p.sum() == pytest.approx(1.0, abs=1e-14)
    expected = lifetime.quadrature(edges, tau, b)
    assert max(abs(p - expected)) < 1e-14
    counts = expected * cfg["events"]
    observed, lo, hi = lifetime.fit(counts, edges, b, cfg["search_us"])
    assert lo < tau < hi and abs(tau - observed) < 2e-6
    assert lifetime.fit(counts, edges, 0, cfg["search_us"], False) > tau + 0.2
    assert lifetime.acquire(np.random.default_rng(9), cfg, edges).sum() == cfg["events"]
    with pytest.raises(ArithmeticError):
        lifetime.fit(counts, edges, b, [2.19, 2.21])


def test_waveform_physical_units_and_noiseless_recovery(cfg):
    cfg = cfg["waveform"]
    times = np.array([12, 32, 44])
    q = np.array([6, 12, 4])
    ground = waveform.generate(times, cfg)
    assert not ground[0, :6].any()
    assert (ground >= 0).all() and (ground.sum(1) < 1).all()
    assert (ground.sum(1) > 0.998).all()
    bank = waveform.templates(times, cfg)
    assert abs(ground - bank).max() < 1e-14
    observed = ground * q[:, None] + 0.1
    t_hat, q_hat, base_hat, sse = waveform.reconstruct(observed, bank, times)
    assert (t_hat == times).all()
    assert max(abs(q_hat - q)) < 1e-12 and max(abs(base_hat - 0.1)) < 1e-14
    assert max(sse) < 1e-25
    with pytest.raises(ValueError):
        waveform.generate(times, {**cfg, "decay_ns": 1})
