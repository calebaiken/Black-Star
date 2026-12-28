import math

import pytest
import torch

from blackstar.geometry.actions import rotation
from blackstar.geometry.rotor import Rotor, distance, exponential, hat, logarithm


def real(values):
    return torch.tensor(values, dtype=torch.float64)


@pytest.mark.parametrize("angle", [0.0, 1e-12, 0.1, 2.8, math.pi - 1e-5])
def test_exp_log_rodrigues_and_free_motion(angle):
    axis = real([0.28, -0.71, 0.39])
    v = angle * axis / axis.norm()
    initial = exponential(real([0.3, -0.2, 0.1]))
    rotor = Rotor(initial, v)
    actual = rotor.advance(1.0)
    expected = rotation(real(angle), axis)
    torch.testing.assert_close(actual.base, initial @ expected, atol=1e-13, rtol=1e-13)
    torch.testing.assert_close(actual.base @ v, initial @ v)
    torch.testing.assert_close(logarithm(expected), v, atol=2e-10, rtol=1e-10)
    torch.testing.assert_close(actual.advance(-1).base, initial, atol=1e-12, rtol=1e-12)
    assert abs(distance(initial, actual.base) - angle) < 1e-12


def test_parallel_transport_and_regular_derivative():
    identity = torch.eye(3, dtype=torch.double)
    w = real([0.7, 0.8, -0.5])
    u = real([-0.3, 0.05, 0.4])
    rotor = Rotor(identity, w)
    field = Rotor(identity, u)
    tangent = torch.autograd.functional.jvp(exponential, w * 0, u)[1]
    torch.testing.assert_close(tangent, hat(u))
    moved = rotor.transport(field, 1)
    torch.testing.assert_close(moved.omega.norm(), u.norm())
    eps = 1e-5
    speed = (rotor.transport(field, eps).omega - rotor.transport(field, -eps).omega) / (2 * eps)
    torch.testing.assert_close(speed, -torch.linalg.cross(w, u) / 2, atol=1e-9, rtol=0)
    with pytest.raises(ValueError):
        rotor.transport(moved, 1)


def test_distance_at_cut_and_rejected_inputs():
    identity = torch.eye(3, dtype=torch.double)
    half = real([1, -1, -1]).diag()
    assert distance(identity, half) == math.pi
    with pytest.raises(ValueError):
        logarithm(half)
    for bad in (-identity, 2 * identity, torch.zeros_like(identity)):
        with pytest.raises(ValueError):
            logarithm(bad)
    with pytest.raises(ValueError):
        exponential(real([65, 0, 0]))
