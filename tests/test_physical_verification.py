from fractions import Fraction

import pytest
import torch

from blackstar.sentinel_v3 import Outcome as O
from blackstar.sentinel_v3 import check, convert
from blackstar.sentinel_v3.physical import balance, particle_invariants


def test_exact_unit_factors_and_conventions():
    assert convert("1", "kg*m^2/s^2", "J") == 1
    assert convert("1", "kWh", "J") == 3600000
    assert convert("-40", "degC", "degF") == -40
    assert convert(0, "degC", "K") == Fraction(27315, 100)
    assert convert("1", "eV", "J") == Fraction(1602176634, 10**28)
    claim = {"check": "natural", "source": "m", "candidate": -1, "convention": "hbar=c=1"}
    assert check(claim).outcome == O.VERIFIED
    assert check(claim | {"convention": "c=1"}).outcome == O.UNSUPPORTED
    assert check(claim | {"source": "K"}).outcome == O.UNSUPPORTED
    assert (
        check(
            {
                "check": "conversion",
                "source": "degC",
                "target": "K",
                "value": -274,
                "candidate": 0,
            }
        ).outcome
        == O.DOMAIN_VIOLATION
    )
    assert (
        check(
            {"check": "conversion", "source": "J", "target": "m", "value": 1, "candidate": 1}
        ).outcome
        == O.DIMENSIONALLY_INCONSISTENT
    )


def test_conservation_requires_conditions_and_signs():
    claim = {"check": "balance", "law": "energy", "values": [1, 0.8, 0.7]}
    assert check(claim).outcome == O.ASSUMPTION_DEPENDENT
    assert check(claim | {"environment": "damped"}).outcome == O.CONTRADICTED
    assert (
        check(claim | {"environment": "damped", "exchanges": [-0.2, -0.1]}).outcome
        == O.VERIFIED
    )
    assert (
        check(claim | {"environment": "isolated", "exchanges": [-0.2, -0.1]}).outcome
        == O.CONTRADICTED
    )
    assert (
        check(claim | {"environment": "damped", "values": [1, 2], "exchanges": [1]}).outcome
        == O.CONTRADICTED
    )
    assert (
        check(claim | {"environment": "driven", "values": [1, 2], "exchanges": [1]}).outcome
        == O.VERIFIED
    )
    assert (
        check(claim | {"environment": "isolated", "values": [1, 1 + 7e-7, 1 + 14e-7]}).outcome
        == O.CONTRADICTED
    )


def test_cartesian_binary_orbit_and_rotation():
    # Equal masses at antipodes, inertial coordinates. Constant unit angular speed.
    q = torch.tensor([[[1, 0, 0], [-1, 0, 0]], [[0, 1, 0], [0, -1, 0]]], dtype=torch.double)
    v = torch.stack((-q[..., 1], q[..., 0], q[..., 2]), -1)
    values = particle_invariants(q, v, [1.0, 1.0], [-2.0, -2.0])
    assert torch.equal(
        values["angular_momentum"], torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]])
    )
    for law, x in values.items():
        assert balance(law, x, "isolated").outcome == O.VERIFIED
    assert balance("momentum", [[1.0, 2.0], [1.0, -2.0]], "isolated").outcome == O.CONTRADICTED


@pytest.mark.parametrize(
    "density,expected",
    [
        ([0.5, 1.5], O.VERIFIED),
        ([0.5, 0.5], O.CONTRADICTED),
        ([-1, 3], O.DOMAIN_VIOLATION),
        ([float("inf")], O.NUMERICALLY_UNRESOLVED),
    ],
)
def test_probability(density, expected):
    assert (
        check({"check": "probability", "density": density, "spacing": 0.5}).outcome == expected
    )


def test_symbolic_oscillator():
    claim = {
        "check": "ode",
        "candidate": "cos(x)",
        "coefficients": ["1", "0", "1"],
        "forcing": "0",
        "conditions": [
            {"at": "0", "order": 0, "value": "1", "kind": "initial"},
            {"at": "0", "order": 1, "value": "0", "kind": "initial"},
            {"at": "pi", "order": 0, "value": "-1", "kind": "boundary"},
        ],
    }
    report = check(claim)
    assert report.outcome == O.VERIFIED
    assert [item.method for item in report.evidence] == [
        "equation",
        "initial",
        "initial",
        "boundary",
    ]
    assert check(claim | {"candidate": "2*cos(x)"}).outcome == O.CONTRADICTED
    assert check(claim | {"candidate": "cos(2*x)"}).outcome == O.CONTRADICTED


def test_heat_operator_and_units():
    claim = {
        "check": "pde",
        "context": {"symbols": {"t": "1", "x": "1"}},
        "candidate": "exp(-t)*sin(x)",
        "terms": [
            {"axes": ["t"], "coefficient": "1"},
            {"axes": ["x", "x"], "coefficient": "-1"},
        ],
        "forcing": "0",
        "conditions": [
            {"axes": [], "at": {"t": "0"}, "value": "sin(x)", "kind": "initial"},
            {"axes": [], "at": {"x": "0"}, "value": "0", "kind": "boundary"},
        ],
    }
    assert check(claim).outcome == O.VERIFIED
    assert check(claim | {"candidate": "exp(t)*sin(x)"}).outcome == O.CONTRADICTED
    assert (
        check(claim | {"context": {"symbols": {"x": "m", "t": "s"}}}).outcome
        == O.DIMENSIONALLY_INCONSISTENT
    )


def test_parity_and_resolution():
    assert (
        check({"check": "symmetry", "candidate": "x**3+x", "parity": "odd"}).outcome
        == O.VERIFIED
    )
    assert (
        check({"check": "symmetry", "candidate": "x**3+x", "parity": "even"}).outcome
        == O.CONTRADICTED
    )
    assert (
        check(
            {"check": "convergence", "estimates": [1.25, 1.0625, 1.015625], "min_order": 2}
        ).outcome
        == O.VERIFIED
    )
    assert (
        check({"check": "convergence", "estimates": [1.0, 1.0, 1.0]}).outcome
        == O.NUMERICALLY_UNRESOLVED
    )
    assert (
        check(
            {"check": "residual", "values": [1000], "precision": "float32", "tolerance": 1e-12}
        ).outcome
        == O.CONTRADICTED
    )
    assert check({"check": "residual", "values": []}).outcome == O.INCONCLUSIVE


def test_pole_in_condition_and_trivial_operator():
    claim = {
        "check": "ode",
        "coefficients": ["0", "1"],
        "candidate": "x*x/x",
        "forcing": "1",
        "conditions": [{"at": "0", "kind": "initial", "order": 0, "value": "0"}],
    }
    assert check(claim).outcome == O.DOMAIN_VIOLATION
    assert (
        check(
            {
                "check": "pde",
                "candidate": "x**2",
                "terms": [
                    {"axes": ["x"], "coefficient": "1"},
                    {"axes": ["x"], "coefficient": "-1"},
                ],
                "forcing": "0",
            }
        ).outcome
        == O.UNSUPPORTED
    )


def test_numerical_evidence_requires_resolution():
    assert (
        check({"check": "convergence", "estimates": [0, 1, 2], "min_order": 1e-16}).outcome
        != O.VERIFIED
    )
    assert (
        check(
            {"check": "convergence", "estimates": [1.25, 1.0625, 1.015625], "min_order": 2}
        ).outcome
        == O.VERIFIED
    )
    assert (
        check(
            {
                "check": "balance",
                "law": "energy",
                "environment": "isolated",
                "values": [1, 1],
                "exchanges": [float("nan")],
            }
        ).outcome
        == O.NUMERICALLY_UNRESOLVED
    )
    assert (
        check(
            {
                "check": "residual",
                "precision": "float32",
                "values": [1e40],
                "scale": 1e40,
                "tolerance": 2,
            }
        ).outcome
        == O.NUMERICALLY_UNRESOLVED
    )


def test_declared_precision_applies_to_inputs_before_reductions():
    for claim in (
        {"check": "residual", "values": [1e-55]},
        {"check": "probability", "density": [1e40], "spacing": 1e-40},
        {
            "check": "balance",
            "law": "momentum",
            "environment": "isolated",
            "values": [1e40, 1e40],
            "scale": 1e40,
        },
        {"check": "convergence", "estimates": [1e42, 1e41, 1e40]},
    ):
        assert check({**claim, "precision": "float32"}).outcome == O.NUMERICALLY_UNRESOLVED
        assert check({**claim, "precision": "float64"}).outcome == O.VERIFIED
