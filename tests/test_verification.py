from fractions import Fraction

import pytest
import torch

from blackstar.sentinel import ENERGY, LENGTH, MASS, ONE, VELOCITY, DimensionError
from blackstar.verification import (
    balance,
    convergence,
    convert,
    differential,
    natural_power,
    residual,
    verify,
)


@pytest.mark.parametrize(
    "expr,ref,status",
    [
        ("x/x", "1", "ASSUMPTION_DEPENDENT"),
        ("1/0", "0", "CONTRADICTED"),
        ("1/(x-x)", "1", "CONTRADICTED"),
        ("-x", "x", "CONTRADICTED"),
        ("x", "2*x", "CONTRADICTED"),
        ("x**2", "x**3", "CONTRADICTED"),
        ("y", "x", "CONTRADICTED"),
        ("sin(x)", "x", "UNSUPPORTED"),
        ("x**10000", "x", "UNSUPPORTED"),
        ("__import__('os')", "x", "UNSUPPORTED"),
        ("1+x", "1+x+x**2/2", "CONTRADICTED"),
    ],
)
def test_adversaries(expr, ref, status):
    assert verify(expr, ref, {"x": ONE, "y": ONE}).outcome == status


def test_units_and_calculus():
    assert convert(36, "km/h", "m/s") == 10 and convert(1, "cm", "m") == Fraction(1, 100)
    with pytest.raises(DimensionError):
        convert(1, "kg", "m")
    assert natural_power(MASS) == natural_power(ENERGY) == 1
    dims = {"m": MASS, "v": VELOCITY, "x": LENGTH}
    assert verify("m*v", "m*v**2", dims).outcome == "DIMENSIONALLY_INCONSISTENT"
    assert verify("m*v**2", "m*v**2/2", dims).outcome == "CONTRADICTED"
    assert verify("x/x", "1", dims, ["x"]).outcome == "VERIFIED"
    assert verify("2*x", "x**3", {"x": ONE}, operation="derivative").outcome == "CONTRADICTED"
    assert verify("x**2+1", "2*x", {"x": ONE}, operation="primitive").outcome == "VERIFIED"


def test_diagnostics():
    z = torch.zeros(1)
    assert balance(torch.tensor([1.0, 2.0]), z).outcome == "CONTRADICTED"
    assert [r.outcome for r in differential(z, z + 1, z)] == [
        "VERIFIED",
        "CONTRADICTED",
        "VERIFIED",
    ]
    assert residual(z, tolerance=1e-12).outcome == "NUMERICALLY_UNRESOLVED"
    assert residual(torch.tensor([])).outcome == "INCONCLUSIVE"
    assert convergence(z + 4, z + 1, z + 0.25, 2).outcome == "VERIFIED"
