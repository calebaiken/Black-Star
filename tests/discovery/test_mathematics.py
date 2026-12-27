from fractions import Fraction

import pytest
import sympy as sp

from blackstar.conjecture.domains import Field, coefficients
from blackstar.conjecture.ir import Parts
from blackstar.conjecture.panel_verify import grade, reconstructed_actions, wedge
from blackstar.conjecture.panels import reachable
from blackstar.discovery.data import build
from blackstar.discovery.mathematics import gap_counts, rational_lie


def partitions(n, largest):
    if n == 0:
        return 1
    return sum(partitions(n - j, j) for j in range(1, min(n, largest) + 1))


def test_partition_numbers_and_independent_count():
    a = coefficients((Parts(1, 24),), 12).values
    assert a == (1, 1, 2, 3, 5, 7, 11, 15, 22, 30, 42, 56, 77)
    assert a == tuple(partitions(n, n) for n in range(13))


@pytest.mark.parametrize("m", [2, 3, 4, 5])
def test_euler_and_glaisher_fixtures(m):
    assert coefficients((Parts(1, 24, m, tuple(range(1, m))),), 24) == coefficients(
        (Parts(1, 24, cap=m - 1),), 24
    )


@pytest.mark.parametrize(("minimum", "residues"), [(1, (1, 4)), (2, (2, 3))])
def test_rogers_ramanujan_both_prefix_fixtures(minimum, residues):
    v = gap_counts(24, minimum)
    assert v == coefficients((Parts(1, 24, 5, residues),), 24).values
    assert v != coefficients((Parts(1, 24),), 24).values


def test_harmonic_duffing_derivative_coordinate_shear_and_damping():
    one = [(0, 0, 1)]
    h = [(2, 0, Fraction(1, 2)), (0, 2, Fraction(1, 2))]
    f = Field(((0, 1, 1),), ((1, 0, -1),))
    assert not rational_lie(h, one, f)
    d = Field(f.dx, (*f.dy, (3, 0, -1)))
    assert not rational_lie([*h, (4, 0, Fraction(1, 4))], one, d)
    sheared = Field(((1, 0, -1), (0, 1, 2)), ((1, 0, -1), (0, 1, 1)))
    assert not rational_lie([(2, 0, 1), (1, 1, -2), (0, 2, 2)], one, sheared)
    assert sheared.at(5, 3) == (1, -2)
    for epsilon in (-1, 1):
        control = Field(((0, 1, 100000),), ((1, 0, -100000), (0, 1, epsilon)))
        assert rational_lie(h, one, control) == ((0, 2, epsilon),)
    x, y = sp.symbols("x y")
    energy = (x * x + y * y) / 2 + x**4 / 4
    assert sp.Poly(energy.diff(x) * y + energy.diff(y) * (-x - x**3), x, y).is_zero


def test_rational_invariant_domain_and_dependence():
    flow = Field(((1, 0, 1),), ((0, 1, 1),))
    assert not rational_lie([(1, 0, 1)], [(0, 1, 1)], flow)  # x/y on y != 0
    for n, d in [
        ([], [(0, 0, 1)]),
        ([(0, 0, 1)], [(0, 0, 1)]),
        ([(1, 0, 1)], [(1, 0, 1)]),
        ([(1, 0, 1)], []),
    ]:
        with pytest.raises(ValueError):
            rational_lie(n, d, flow)
    assert not wedge([(1, 1, 1)], [(2, 2, 1)])
    assert wedge([(1, 0, 1)], [(0, 1, 1)])  # two independent integrals of the zero field


@pytest.mark.parametrize("domain", ["A", "B"])
def test_independent_generators_reconstruction_and_exact_grading(domain):
    cases = build(domain, "smoke", 4, 1)
    for e in cases:
        witness = reachable(domain, e.target)[1]
        assert grade(e.system, e.observation, witness) == (True, True, True)
    # At least one recovered and exactly checked program without consulting the plant.
    assert any(
        reachable(domain, e.target)[1].terms in list(reconstructed_actions(e.observation))
        for e in cases
    )
