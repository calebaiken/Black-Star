"""The escape check is about a real Hamiltonian. Finite-step trajectories are separate."""

import math
from decimal import Decimal, localcontext
from fractions import Fraction

import numpy as np
import pytest
import torch

from blackstar.geometry import confinement as proof
from blackstar.sentinel_v3.types import Outcome
from examples.audit_duffing_escape import duffing_energy, potential, summary, verlet


def weights(scale=1.0):
    # V(x)=scale*tanh(tanh(x)).
    return {
        "0.weight": torch.ones((1, 1), dtype=torch.float64),
        "0.bias": torch.zeros(1, dtype=torch.float64),
        "2.weight": torch.ones((1, 1), dtype=torch.float64),
        "2.bias": torch.zeros(1, dtype=torch.float64),
        "4.weight": torch.full((1, 1), scale, dtype=torch.float64),
    }


def test_tanh_enclosures_independent_decimal():
    with localcontext() as ctx:
        ctx.prec = 80
        for magnitude in [
            0.0,
            math.ulp(0.0),
            1e-8,
            0.15,
            2.1,
            7.9,
            math.nextafter(8, 0),
            8.0,
            30.0,
        ]:
            for x in (magnitude, -magnitude):
                a, b = proof._tanh(Fraction(x))
                e = (2 * Decimal.from_float(x)).exp()
                assert a <= Fraction((e - 1) / (e + 1)) <= b
                assert b - a <= Fraction(1, 32768)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_speed_bound_and_continuous_escape(sign):
    # All along either ray |V| < 1. Starting with kinetic energy 2 gives |p|>1.
    report = proof.verify_escape(weights(), 0.0, sign * 2)
    assert report.outcome == Outcome.VERIFIED
    values = report.evidence[0].measurements
    assert values["direction"] == sign
    assert 0.5 < values["kinetic_lower"] <= 2 - math.tanh(math.tanh(sign * 100))


def test_one_sided_barrier_and_limits(monkeypatch):
    # Positive velocity turns around at finite q, as tanh(tanh(q)) increases.
    assert proof.verify_escape(weights(10), 0.0, 2.0).outcome == Outcome.INCONCLUSIVE
    assert proof.verify_escape(weights(10), 0.0, -2.0).outcome == Outcome.VERIFIED
    for p in (0.0, 1.0, -1.0):
        assert proof.verify_escape(weights(0), 0.0, p).outcome == Outcome.INCONCLUSIVE
    monkeypatch.setattr(proof, "_LIMIT", 0)
    assert proof.verify_escape(weights(), 0.0, 5.0).outcome == Outcome.INCONCLUSIVE


def test_negative_weights_unbounded_interval_and_interior_extrema():
    # If sufficient energy appears only at the endpoints, a barrier can be missed.
    # The two translates below form a bump near q=3 but vanish at infinity.
    params = {
        "0.weight": torch.ones((2, 1), dtype=torch.float64),
        "0.bias": torch.tensor([-2.0, -4.0], dtype=torch.float64),
        "2.weight": torch.eye(2, dtype=torch.float64),
        "2.bias": torch.zeros(2, dtype=torch.float64),
        "4.weight": torch.tensor([[4.0, -4.0]], dtype=torch.float64),
    }
    v, _ = potential(params, [0, 3, 1000])
    assert v[1] > v[0] + 2 > v[2]
    assert proof.verify_escape(params, 0.0, 2.0).outcome == Outcome.INCONCLUSIVE
    assert proof.verify_escape(params, 0.0, -2.0).outcome == Outcome.VERIFIED
    lo, hi = proof._enclose(proof._coefficients(params), Fraction(0), 1, Fraction(0), None)
    assert all(float(lo) <= x <= float(hi) for x in v)


def test_refined_trajectory_uses_independent_derivative():
    x = np.linspace(-2, 2, 19)
    v, tangent = potential(weights(1.25), x)
    np.testing.assert_allclose(v, 1.25 * np.tanh(np.tanh(x)))
    np.testing.assert_allclose(tangent, 1.25 / (np.cosh(x) * np.cosh(np.tanh(x))) ** 2)
    paths = verlet(weights(0), np.array([[0.0, 2.0]]), 4)
    np.testing.assert_allclose(paths[0, :, 0], np.arange(193) * 0.2, rtol=1e-12)
    assert summary(paths)["max_abs_q"] == pytest.approx(38.4)
    assert duffing_energy(Fraction(9, 5), 0) == Fraction(10611, 2500)


@pytest.mark.parametrize("bad", [math.inf, math.nan, 65.0, True])
def test_invalid_claims_rejected(bad):
    with pytest.raises(ValueError):
        proof.verify_escape(weights(), bad, 2.0)
    with pytest.raises(ValueError):
        proof.verify_escape(weights(), 0.0, bad)
    for key, value in (
        ("2.bias", torch.tensor([bad])),
        ("4.weight", torch.ones(1, 3)),
        ("4.bias", torch.tensor(0.0)),
        ("0.bias", torch.zeros(25)),
        ("0.weight", torch.full((1, 1), math.inf, dtype=torch.float64)),
    ):
        with pytest.raises(ValueError):
            proof.verify_escape({**weights(), key: value}, 0.0, 2.0)
