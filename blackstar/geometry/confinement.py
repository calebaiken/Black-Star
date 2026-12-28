"""Sufficient escape test for a specified 1D mechanical Hamiltonian.

Exploratory after Duffing scoring. No model execution, automatic differentiation or
ODE solver enters the proof. The inputs are the actual binary64 coefficients.
"""

import math
from fractions import Fraction as F

import torch

from ..sentinel_v3.types import Evidence, Outcome, Report

_SCALE = 1 << 32
_LIMIT = 512
_ASSUMPTIONS = (
    "continuous, autonomous unit-mass Hamiltonian H=p²/2+V(q) on the real line",
    "V is two tanh layers and an unbiased linear output with the supplied coefficients",
    "initial data and weights interpreted as exact binary fractions",
)


def _tanh(x: F) -> tuple[F, F]:
    """Enclose tanh(x) using exact rationals and outward dyadic rounding."""
    if x < 0:
        lo, hi = _tanh(-x)
        return -hi, -lo
    if x == 0:
        return F(0), F(0)
    if x >= 8:
        # tanh(x) = 1 - 2/(1+exp(2x)) > 1 - 2/2^16.
        return F(32767, 32768), F(1)
    # Bound exp(x/8) on [0,1] with Taylor degree 10. The tail is at
    # most 2/11! by a geometric majorant. Its 16th power is exp(2x).
    # Cap integer sizes even for subnormal inputs. Truncation moves x down by
    # <1/_SCALE. Since 0 <= tanh' <= 1, add one extra unit on the right.
    y = F(math.floor(x * _SCALE), 8 * _SCALE)
    partial = F(1)
    for k in range(10, 0, -1):
        partial = 1 + partial * y / k

    def ratio(e):
        # e is a rational bound on exp(x/8). (E-1)/(E+1) increases in E.
        n, d = e.numerator**16, e.denominator**16
        return (n - d) * _SCALE // (n + d)

    upper = ratio(partial + F(2, math.factorial(11))) + 2
    return F(ratio(partial), _SCALE), min(F(1), F(upper, _SCALE))


def _coefficients(parameters):
    if not isinstance(parameters, dict) or set(parameters) != {
        "0.weight",
        "0.bias",
        "2.weight",
        "2.bias",
        "4.weight",
    }:
        raise ValueError("expected the five potential parameter tensors")
    bias = parameters["0.bias"]
    if not isinstance(bias, torch.Tensor) or bias.ndim != 1 or not 1 <= bias.numel() <= 24:
        raise ValueError("hidden width must be 1..24")
    n = bias.numel()

    def rows(name, shape):
        t = parameters[name]
        if (
            type(t) is not torch.Tensor
            or t.shape != shape
            or t.dtype != torch.float64
            or t.device.type != "cpu"
            or t.layout != torch.strided
            or not (t.abs() <= 64).all()
        ):
            raise ValueError("expected dense CPU binary64 coefficients in [-64,64]")
        return [[F(v) for v in row] for row in t.detach().reshape(shape[0], -1).tolist()]

    return (
        rows("0.weight", (n, 1)),
        rows("0.bias", (n,)),
        rows("2.weight", (n, n)),
        rows("2.bias", (n,)),
        rows("4.weight", (1, n))[0],
    )


def _linear(weights, inputs, bias=F(0)):
    lo = hi = bias
    for w, (a, b) in zip(weights, inputs, strict=True):
        lo += w * (a if w >= 0 else b)
        hi += w * (b if w >= 0 else a)
    return lo, hi


def _enclose(layers, q, direction, left, right):
    """Bound V(q+direction*s) throughout [left,right], right=None meaning infinity."""
    w1, b1, w2, b2, out = layers
    first = []
    for (w,), (bias,) in zip(w1, b1, strict=True):
        a = _tanh(w * (q + direction * left) + bias)
        if right is not None:
            b = _tanh(w * (q + direction * right) + bias)
        elif w:
            limit = F(1 if w * direction > 0 else -1)
            b = limit, limit
        else:
            b = a
        first.append((min(a[0], b[0]), max(a[1], b[1])))
    second = []
    for weights, (bias,) in zip(w2, b2, strict=True):
        low, high = _linear(weights, first, bias)
        second.append((_tanh(low)[0], _tanh(high)[1]))
    return _linear(out, second)


def verify_escape(parameters: dict, q0: float, p0: float) -> Report:
    """Prove motion in the initial direction with speed >1 for all t >= 0, or abstain.

    The input is a local potential state dict, not an executable network. The
    result concerns the continuous ODE only. A discrete integrator is a separate claim.
    """
    if any(type(x) is not float or not abs(x) <= 64 for x in (q0, p0)):
        raise ValueError("expected two finite binary64 initial values in [-64,64]")
    layers = _coefficients(parameters)
    q, p = F(q0), F(p0)
    direction = 1 if p > 0 else -1
    energy = p * p / 2 + _enclose(layers, q, direction, F(0), F(0))[0]
    # The map u -> u/(1-u) compactifies the forward ray. Subdivide in u
    # so even the final unbounded interval is included and bounded analytically.
    pending = [(F(0), F(1))]
    accepted = []
    complete = False
    for _ in range(_LIMIT):
        a, b = pending.pop()
        left = a / (1 - a)
        right = None if b == 1 else b / (1 - b)
        lower, upper = _enclose(layers, q, direction, left, right)
        if energy - upper > F(1, 2):
            accepted.append(upper)
            if not pending:
                complete = True
                break
        elif b - a > F(1, 2**16) and energy - lower > F(1, 2):
            mid = (a + b) / 2
            pending.extend(((a, mid), (mid, b)))
        else:
            break
    if not complete:
        return Report(
            Outcome.INCONCLUSIVE,
            "escape",
            "could not certify a positive speed margin over the whole ray",
            assumptions=_ASSUMPTIONS,
            obligations=("bound the potential more tightly or use another argument",),
        )
    # Floor the gap before reporting it. All reported dyadics here fit binary64.
    floor = math.floor((energy - max(accepted)) * _SCALE)
    return Report(
        Outcome.VERIFIED,
        "escape",
        "the continuous learned orbit leaves every bounded interval in forward time",
        "sufficient",
        assumptions=_ASSUMPTIONS,
        evidence=(
            Evidence(
                "rational interval cover",
                "p²/2 exceeds 1/2 on the forward ray. The momentum cannot change sign. "
                "The bounded smooth potential and conserved energy give global existence.",
                {
                    "direction": direction,
                    "intervals": len(accepted),
                    "kinetic_lower": floor / _SCALE,
                },
            ),
        ),
    )
