"""Additional post-study challenges. No verifier, symbolic engine or model imports."""

import argparse
import json
import random
import secrets
from dataclasses import asdict
from fractions import Fraction
from itertools import pairwise
from pathlib import Path

from .adversaries import Case, digest

VERSION = "structural-claims-1"
GROUPS = 32


def interpolate(values):
    """Recover integer coefficients from f(0)..f(d) by exact forward differences."""
    coefficients = [Fraction()] * len(values)
    basis = [Fraction(1)]
    for i in range(len(values)):
        for j, c in enumerate(basis):
            coefficients[j] += c * values[0]
        basis = [(a - i * b) / (i + 1) for a, b in zip([0, *basis], [*basis, 0])]
        values = [b - a for a, b in pairwise(values)]
    if any(c.denominator != 1 for c in coefficients):
        raise ValueError("expected integer polynomial")
    return [int(c) for c in coefficients]


def render(coefficients):
    return (
        "+".join(f"({c})*x**{i}" if i else str(c) for i, c in enumerate(coefficients) if c)
        or "0"
    )


def polynomial(rng, k, m):
    """Random combinations of low-degree factors. Independently evaluate at integers."""
    a, b = rng.sample(range(1, 7), 2)
    d = rng.choice((2, 3, 4))
    text = f"({a}*x-{k})**{d}*(x**2+{b}*x+{m})"

    def value(z):
        return (a * z - k) ** d * (z * z + b * z + m)

    coefficients = interpolate([value(i) for i in range(d + 3)])
    for z in (-3, -1, 9):
        if sum(c * z**i for i, c in enumerate(coefficients)) != value(z):
            raise ValueError("interpolation failed")
    return text, coefficients


def pair(operation, corruption, evidence, base, good, bad, level=3):
    for label, variant in ((True, good), (False, bad)):
        yield Case(
            operation, level, "clean" if label else corruption, label, evidence, base | variant
        )


def group(k, rng):
    m = rng.randrange(2, 6)
    source, coefficients = polynomial(rng, k, m)
    derivative = [c * i for i, c in enumerate(coefficients) if i]
    wrong = derivative.copy()
    wrong[rng.randrange(len(wrong))] += 1
    yield from pair(
        "interpolated_derivative",
        "one_coefficient",
        "forward differences plus termwise derivative",
        {"check": "derivative", "reference": source},
        {"candidate": render(derivative)},
        {"candidate": render(wrong)},
    )
    integral = sum(
        Fraction(c * (2 ** (i + 1) - (-1) ** (i + 1)), i + 1)
        for i, c in enumerate(coefficients)
    )
    yield from pair(
        "signed_interval",
        "reversed_bounds",
        "integrate interpolated coefficients over [-1,2]",
        {"check": "definite_integral", "reference": source, "bounds": ["-1", "2"]},
        {"candidate": str(integral)},
        {"candidate": str(-integral)},
    )
    yield from pair(
        "constant_family",
        "half_range",
        "over the reals C cubed is onto, C squared misses negative offsets",
        {
            "check": "general_integral",
            "reference": str(k),
            "context": {"symbols": {"x": "1", "C": "1"}},
        },
        {"candidate": f"{k}*x+C**3"},
        {"candidate": f"{k}*x+C**2"},
    )
    yield from pair(
        "shifted_branch",
        "wrong_branch",
        "split the absolute value at the shift",
        {"check": "identity", "reference": f"abs(x-{k})"},
        {"candidate": f"x-{k} if x>={k} else {k}-x"},
        {"candidate": f"x-{k} if x>={k - 1} else {k}-x"},
    )
    # All potential roots are integral and inside [−k,k+m]. Exclude the removable pole.
    roots = [
        str(x) for x in range(-k, k + m + 1) if x != k and (x + k) * (x - k) * (x - k - m) == 0
    ]
    yield from pair(
        "rational_roots",
        "removable_pole",
        "enumerate roots of three linear factors and omit the pole",
        {"check": "solution_set", "reference": f"(x+{k})*(x-{k})*(x-{k + m})/(x-{k})=0"},
        {"solutions": roots},
        {"solutions": roots + [str(k)]},
    )
    conjugates = [f"{k}+{m}*I", f"{k}-{m}*I"]
    yield from pair(
        "complex_shift",
        "missing_conjugate",
        "translate the roots of z squared equals minus m squared",
        {
            "check": "solution_set",
            "context": {"domain": "complex"},
            "reference": f"(x-{k})**2+{m * m}=0",
        },
        {"solutions": conjugates},
        {"solutions": conjugates[:1]},
    )
    yield from pair(
        "squared_exclusion",
        "changed_limit",
        "the squared exclusion removes the same point as the denominator",
        {
            "check": "identity",
            "reference": f"(x**2-{k * k})/(x-{k})",
            "context": {"nonzero": [f"(x-{k})**2"]},
        },
        {"candidate": f"x+{k}"},
        {"candidate": f"x+{k + 1}"},
    )
    yield from pair(
        "simultaneous_shift",
        "wrong_coordinate",
        "swap both variables simultaneously",
        {
            "check": "step",
            "context": {"symbols": {"x": "1", "y": "1"}, "nonzero": ["x-y"]},
            "previous": f"{k}*x-y",
            "transformation": "substitute",
            "substitutions": {"x": "y", "y": "x"},
        },
        {"result": f"{k}*y-x"},
        {"result": f"{k}*x-y"},
        2,
    )
    yield from pair(
        "kinematics",
        "wrong_displacement",
        "solve y=x+k*t*v at positive time",
        {
            "check": "step",
            "previous": f"y=x+{k}*t*v",
            "variable": "v",
            "transformation": "rearrange",
            "context": {
                "symbols": {"x": "m", "y": "m", "v": "m/s", "t": "s"},
                "positive": ["t"],
            },
        },
        {"result": f"v=(y-x)/({k}*t)"},
        {"result": f"v=(y+x)/({k}*t)"},
    )
    left = f"{m}*(x-{k})=0"
    mid = f"{m}*x-{m * k}=0"

    def chain(delta):
        final = f"x={k + delta}"
        return {
            "steps": [
                {"previous": left, "result": mid, "transformation": "expand"},
                {
                    "previous": mid,
                    "result": f"{m}*x={m * k}",
                    "transformation": "add",
                    "operand": str(m * k),
                },
                {
                    "previous": f"{m}*x={m * k}",
                    "result": final,
                    "transformation": "divide",
                    "operand": str(m),
                },
            ]
        }

    yield from pair(
        "three_steps",
        "last_step",
        "unique linear zero and two-sided division",
        {"check": "derivation", "expression": left, "problem": "Isolate x"},
        chain(0),
        chain(1),
    )
    yield from pair(
        "damped_oscillation",
        "wrong_initial_slope",
        "characteristic roots -1 plus or minus i*m",
        {
            "check": "ode",
            "candidate": f"{k}*exp(-x)*cos({m}*x)",
            "forcing": "0",
            "coefficients": [str(1 + m * m), "2", "1"],
        },
        *(
            {"conditions": [{"kind": "initial", "order": 1, "at": "0", "value": str(slope)}]}
            for slope in (-k, k)
        ),
    )
    yield from pair(
        "transport",
        "incorrect_speed",
        "a profile translated at speed m satisfies the advection law",
        {
            "check": "pde",
            "candidate": f"sin({k}*(x-{m}*t))",
            "forcing": "0",
            "context": {"symbols": {"x": "1", "t": "1"}},
            "conditions": [
                {"kind": "initial", "at": {"t": "0"}, "axes": [], "value": f"sin({k}*x)"}
            ],
        },
        *(
            {
                "terms": [
                    {"coefficient": "1", "axes": ["t"]},
                    {"coefficient": str(speed), "axes": ["x"]},
                ]
            }
            for speed in (m, m + 1)
        ),
    )
    yield from pair(
        "force_scale",
        "wrong_metric_prefix",
        "one gram centimeter per second squared is 10^-5 newton",
        {"check": "conversion", "value": k, "source": "g*cm/s^2", "target": "N"},
        {"candidate": f"{k}/100000"},
        {"candidate": f"{k}/10000"},
        1,
    )
    yield from pair(
        "torque",
        "swapped_axes",
        "angular impulse equals vector change at each interval",
        {
            "check": "balance",
            "law": "angular_momentum",
            "environment": "external_torque",
            "values": [[0, 0, k], [k, 0, k], [k, -m, k]],
        },
        {"exchanges": [[k, 0, 0], [0, -m, 0]]},
        {"exchanges": [[k, 0, 0], [-m, 0, 0]]},
        2,
    )
    yield from pair(
        "two_densities",
        "local_negativity",
        "both rows sum to k, only nonnegative rows define probabilities",
        {"check": "probability", "spacing": 1 / k},
        {"density": [[k, 0], [1, k - 1]]},
        {"density": [[k, 0], [-1, k + 1]]},
        2,
    )
    yield from pair(
        "vector_refinement",
        "first_order",
        "Euclidean differences shrink by factors four versus two",
        {"check": "convergence", "min_order": 1.5},
        *(
            {"estimates": [[k + h, k - h] for h in hs]}
            for hs in ((1, 0.25, 0.0625), (1, 0.5, 0.25))
        ),
        2,
    )
    yield Case(
        "unknown_dependence",
        3,
        "implicit_function",
        None,
        "parity of y(x) unspecified",
        {
            "check": "symmetry",
            "candidate": f"{k}*y",
            "context": {"symbols": {"x": "1", "y": "1"}, "dependencies": {"y": ["x"]}},
        },
    )
    yield Case(
        "unknown_precision",
        3,
        "lost_resolution",
        None,
        "roundoff obscures changes under a large offset",
        {
            "check": "balance",
            "values": [10**10 + k, 10**10 + k + 1],
            "precision": "float32",
            "scale": 1,
            "environment": "isolated",
            "law": "momentum",
        },
    )


def cases(seed, groups=GROUPS):
    rng = random.Random(seed)
    rows = [row for k in rng.sample(range(6, 61), groups) for row in group(k, rng)]
    if len({digest(r.claim) for r in rows}) != len(rows):
        raise ValueError("duplicate request")
    rng.shuffle(rows)
    return rows


def freeze(seed):
    rows = cases(seed)
    return {
        "version": VERSION,
        "count": len(rows),
        "seed_sha256": digest(seed),
        "sha256": digest([asdict(r) for r in rows]),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    if args.create:
        with args.key.open("x") as f:
            f.write(str(secrets.randbits(128)))
    print(json.dumps(freeze(int(args.key.read_text())), indent=2))
