"""Exploratory finite-range check of the frozen FP32 units, without any new fitting."""

import argparse
import math
import struct
from fractions import Fraction
from pathlib import Path

from ..generalization.partition import sha, write
from .config import RECORDS, settings
from .lock import load_lock

# Four products, at most three additions. Round-to-nearest binary32.
UNIT_ROUNDOFF = Fraction(1, 2**24)
GAMMA = 7 * UNIT_ROUNDOFF / (1 - 7 * UNIT_ROUNDOFF)


def coefficients(weights):
    """Return the exact binary fractions stored in the additive unit."""
    values = [row[0] for row in weights["add"]]
    if len(values) != 4 or len(weights["multiply"]) != 4:
        raise ValueError("expected four inputs")
    for v in [*values, *weights["multiply"]]:
        if (
            not math.isfinite(v)
            or abs(v) > 1
            or struct.unpack("f", struct.pack("f", v))[0] != v
            or Fraction(v).denominator > 2**64
        ):
            raise ValueError("need normal FP32 weights in the bounded range")
    return [Fraction(v) for v in values]


def bound(weights, u, n, z):
    """Enclose the decrement residual for every input in this integer box.

    Exact rational extrema of an affine expression occur at box vertices.
    Each input, product and partial sum has moderate magnitude. Any nonzero
    exact value is at least 2**-64 here. Bound the rounding contribution
    by gamma_7 times the sum of the four maximum absolute products.
    """
    intervals = [u, n, z, (1, 1)]
    if any(
        len(pair) != 2
        or pair[0] > pair[1]
        or any(type(v) is not int or abs(v) > 2048 for v in pair)
        for pair in intervals
    ):
        raise ValueError("bounded integer endpoints required")
    w = coefficients(weights)
    errors = [v - t for v, t in zip(w, [0, 1, 0, -1], strict=True)]
    lo, hi, scale = Fraction(0), Fraction(0), Fraction(0)
    for e, v, (a, b) in zip(errors, w, intervals, strict=True):
        lo += min(a * e, b * e)
        hi += max(a * e, b * e)
        scale += abs(v) * max(abs(a), abs(b))
    margin = GAMMA * scale
    lo, hi = lo - margin, hi + margin
    half = Fraction(1, 2)
    if -half < lo and hi < half:
        outcome = "all_correct"
    elif lo > half or hi < -half:
        outcome = "all_wrong"
    else:
        outcome = "unresolved"
    return {
        "coefficient": u,
        "degree": n,
        "offset": z,
        "error_min": math.nextafter(float(lo), -math.inf),
        "error_max": math.nextafter(float(hi), math.inf),
        "fp32_margin": math.nextafter(float(margin), math.inf),
        "decrement": outcome,
        # (1 + w_i(x_i-1)) factors. The fourth input is always 1, and all
        # products of any subset of the remaining integer factors fit exactly.
        "exact_product": list(weights["multiply"][:3]) == [1, 1, 0],
    }


def assess(lock):
    fits = {}
    for seed in settings()["seeds"]:
        entry = lock["fits"][f"units-{seed}"]
        w = entry["weights"]
        fits[str(seed)] = {
            "weights_sha256": entry["checkpoints"]["last"]["weights_sha256"],
            "expanded_validation": bound(w, (-40, 40), (2, 6), (-3, 3)),
            "degree": [bound(w, (110, 157), (n, n), (3, 3)) for n in (7, 8, 9)],
            "magnitude": [bound(w, (1000, 1999), (n, n), (3, 3)) for n in range(2, 7)],
            "target": [bound(w, (113, 155), (2, 6), (z, z)) for z in (0, 3)],
        }
    return {
        "analysis": "exploratory-affine-fp32-boxes-1",
        "lock_sha256": sha(lock),
        "gamma": str(GAMMA),
        "fits": fits,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--lock", type=Path, default=RECORDS / "training.json")
    args = p.parse_args()
    write(args.output, assess(load_lock(args.lock)))
