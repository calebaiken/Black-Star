"""A preregistered challenge generator. No verifier, model or symbolic-library calls."""

import argparse
import hashlib
import json
import random
import secrets
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

VERSION = "scientific-claims-1"
DEV_SEED = 46097
DEV_GROUPS = 6
TEST_GROUPS = 24


@dataclass(frozen=True)
class Case:
    operation: str
    difficulty: int
    corruption: str
    valid: bool | None
    oracle: str
    claim: dict


def group(k, rng, held_out):
    """Integer identities, explicit counterexamples and exact rational unit factors."""
    n = rng.randrange(2, 7)
    m = rng.randrange(2, 10)
    x = rng.choice(("s", "u", "r", "z") if held_out else ("x", "t"))
    ctx = {"symbols": {x: "1"}}

    def pair(op, difficulty, error, oracle, base, good, bad):
        for valid, delta in ((True, good), (False, bad)):
            yield Case(op, difficulty, "clean" if valid else error, valid, oracle, base | delta)

    def eq(good, bad):
        return {"candidate": good}, {"candidate": bad}

    identity = {"check": "identity", "context": ctx}
    yield from pair(
        "sum",
        1,
        "sign",
        "evaluate at 0",
        identity | {"reference": f"({x}+{k})+({x}-{m})"},
        *eq(f"2*{x}+{k - m}", f"2*{x}+{k + m}"),
    )
    yield from pair(
        "power",
        1,
        "wrong_power",
        "evaluate at 2",
        identity | {"reference": f"{k}*{x}**{n}*{x}"},
        *eq(f"{k}*{x}**{n + 1}", f"{k}*{x}**{n}"),
    )
    yield from pair(
        "expand",
        2,
        "missing_factor",
        "binomial coefficients at 1",
        {
            "check": "step",
            "context": ctx,
            "transformation": "expand",
            "previous": f"({x}+{k})**2",
        },
        {"result": f"{x}**2+{2 * k}*{x}+{k * k}"},
        {"result": f"{x}**2+{k}*{x}+{k * k}"},
    )
    yield from pair(
        "factor",
        2,
        "wrong_coefficient",
        "difference of squares at 0",
        {
            "check": "step",
            "context": ctx,
            "transformation": "factor",
            "previous": f"{x}**2-{k * k}",
        },
        {"result": f"({x}-{k})*({x}+{k})"},
        {"result": f"({x}-{k + 1})*({x}+{k})"},
    )
    yield from pair(
        "rational",
        3,
        "invalid_cancellation",
        "undefined at removable pole",
        identity | {"reference": f"({x}**2-{k * k})/({x}-{k})", "candidate": f"{x}+{k}"},
        {"context": ctx | {"nonzero": [f"{x}-{k}"]}},
        {},
    )
    yield from pair(
        "division",
        2,
        "zero_divisor",
        "denominator at symbolic substitution",
        identity | {"reference": str(k)},
        *eq(f"{k * m}/{m}", f"{k}/({x}-{x})"),
    )
    yield from pair(
        "real_root",
        2,
        "domain_extension",
        "principal value at negative input",
        identity | {"reference": f"sqrt(({x}-{k})**2)"},
        *eq(f"abs({x}-{k})", f"{x}-{k}"),
    )
    yield from pair(
        "piecewise",
        3,
        "boundary_point",
        "inspect equality at the breakpoint",
        identity | {"reference": f"({k} if {x}<=0 else -{k})"},
        *eq(f"(-{k} if {x}>0 else {k})", f"(-{k} if {x}>=0 else {k})"),
    )
    yield from pair(
        "solutions",
        2,
        "lost_branch",
        "both roots are real",
        {
            "check": "solution_set",
            "context": ctx,
            "variable": x,
            "reference": f"{x}**2={k * k}",
        },
        {"solutions": [str(-k), str(k)]},
        {"solutions": [str(k)]},
    )
    yield from pair(
        "solutions",
        2,
        "extraneous_root",
        "principal square root is nonnegative",
        {
            "check": "solution_set",
            "context": ctx,
            "variable": x,
            "reference": f"sqrt({x}**2)={k}",
        },
        {"solutions": [str(k), str(-k)]},
        {"solutions": [str(k), str(-k), "0"]},
    )
    yield from pair(
        "integer",
        2,
        "non_integer_root",
        "factor 2 excludes the odd numerator",
        {
            "check": "solution_set",
            "context": ctx | {"domain": "integer"},
            "variable": x,
            "reference": f"2*{x}={2 * k + 1}",
        },
        {"solutions": []},
        {"solutions": [f"{2 * k + 1}/2"]},
    )
    yield from pair(
        "complex",
        2,
        "real_domain_assumed",
        "i squared equals minus one",
        {
            "check": "solution_set",
            "context": ctx | {"domain": "complex"},
            "variable": x,
            "reference": f"{x}**2=-{k * k}",
        },
        {"solutions": [f"{k}*I", f"-{k}*I"]},
        {"solutions": []},
    )
    yield from pair(
        "division",
        3,
        "lost_branch",
        "zero is also a root unless excluded",
        {
            "check": "step",
            "transformation": "divide",
            "previous": f"{x}*({x}-{k})=0",
            "operand": x,
            "result": f"{x}-{k}=0",
            "variable": x,
            "context": ctx,
        },
        {"context": ctx | {"nonzero": [x]}},
        {},
    )
    yield from pair(
        "squaring",
        3,
        "extraneous_root",
        "negative root violates original equality",
        {
            "check": "step",
            "transformation": "power",
            "previous": f"{x}={k}",
            "operand": "2",
            "result": f"{x}**2={k * k}",
            "variable": x,
            "context": ctx,
        },
        {"context": ctx | {"positive": [x]}},
        {},
    )
    yield from pair(
        "substitution",
        2,
        "wrong_substitution",
        "exact integer evaluation",
        {
            "check": "step",
            "transformation": "substitute",
            "context": ctx,
            "previous": f"{x}**2+{m}*{x}",
            "substitutions": {x: str(k)},
        },
        {"result": str(k * (k + m))},
        {"result": str(k * (k - m))},
    )
    yield from pair(
        "derivative",
        1,
        "incorrect_derivative",
        "integer power rule",
        {
            "check": "derivative",
            "context": ctx,
            "variable": x,
            "reference": f"{k}*{x}**{n}+{m}",
        },
        *eq(f"{k * n}*{x}**{n - 1}", f"{k * (n - 1)}*{x}**{n - 1}"),
    )
    yield from pair(
        "primitive",
        2,
        "incorrect_integral",
        "coefficient times new exponent",
        {"check": "primitive", "context": ctx, "variable": x, "reference": f"{k}*{x}**{n}"},
        *eq(f"{k}*{x}**{n + 1}/{n + 1}", f"{k}*{x}**{n + 1}/{n}"),
    )
    yield from pair(
        "general_integral",
        3,
        "missing_integration_constant",
        "arbitrary offset must range over reals",
        {
            "check": "general_integral",
            "context": {"symbols": {x: "1", "C": "1"}},
            "variable": x,
            "constant": "C",
            "reference": f"{2 * k}*{x}",
        },
        *eq(f"{k}*{x}**2+C", f"{k}*{x}**2+{m}"),
    )
    yield from pair(
        "definite_integral",
        2,
        "missing_constant",
        "triangle area",
        {
            "check": "definite_integral",
            "context": ctx,
            "variable": x,
            "reference": f"{2 * k}*{x}",
            "bounds": ["1", str(m)],
        },
        *eq(str(k * (m * m - 1)), str(k * m * m)),
    )
    yield from pair(
        "units",
        1,
        "wrong_conversion",
        "1000 m / 3600 s",
        {"check": "conversion", "value": str(k), "source": "km/h", "target": "m/s"},
        *eq(str(Fraction(5 * k, 18)), str(Fraction(18 * k, 5))),
    )
    yield from pair(
        "dimensions",
        1,
        "incorrect_dimensional_factor",
        "kinetic energy uses two powers of velocity",
        {
            "check": "identity",
            "context": {"symbols": {"M": "kg", "v": "m/s"}},
            "reference": f"{k}*M*v**2/2",
        },
        *eq(f"M*v*v*{k}/2", f"M*v*{k}/2"),
    )
    yield from pair(
        "mechanics",
        1,
        "missing_factor",
        "equal dimensions do not establish the one-half factor",
        {
            "check": "identity",
            "context": {"symbols": {"M": "kg", "u": "m/s"}},
            "reference": f"M*({k}*u)**2/2",
        },
        *eq(f"{k * k}*u*u*M/2", f"{k * k}*M*u**2"),
    )
    yield from pair(
        "ode",
        3,
        "initial_condition",
        "constant acceleration, initial speed zero",
        {
            "check": "ode",
            "context": ctx,
            "variable": x,
            "coefficients": ["0", "0", "1"],
            "forcing": str(2 * k),
            "conditions": [
                {"at": "0", "order": 1, "value": "0", "kind": "initial"},
                {"at": "1", "order": 0, "value": str(k), "kind": "boundary"},
            ],
        },
        *eq(f"{k}*{x}**2", f"{k}*{x}**2+{x}-1"),
    )
    yield from pair(
        "energy",
        2,
        "invalid_conservation",
        "damping dissipates energy",
        {
            "check": "balance",
            "law": "energy",
            "environment": "damped",
            "values": [k + 2, k + 1, k],
        },
        {"exchanges": [-1, -1]},
        {},
    )
    yield from pair(
        "energy",
        2,
        "wrong_work",
        "energy increase equals signed work",
        {
            "check": "balance",
            "law": "energy",
            "environment": "driven",
            "values": [k, k + m, k + 2 * m],
        },
        {"exchanges": [m, m]},
        {"exchanges": [-m, -m]},
    )
    yield from pair(
        "momentum",
        2,
        "unbalanced_impulse",
        "isolated total linear momentum is fixed",
        {"check": "balance", "law": "momentum", "environment": "isolated"},
        {"values": [[k, m], [k, m]]},
        {"values": [[k, m], [k, -m]]},
    )
    yield from pair(
        "mechanics",
        3,
        "physical_assumptions",
        "external torque can change angular momentum even if energy is fixed",
        {"check": "balance", "law": "angular_momentum", "values": [k, k]},
        {"environment": "central"},
        {"environment": "external_torque"},
    )
    yield from pair(
        "probability",
        2,
        "unnormalized",
        "sum of probabilities is one",
        {"check": "probability", "spacing": 1 / k},
        {"density": [k / 4, 3 * k / 4]},
        {"density": [k / 4, k / 4]},
    )
    yield from pair(
        "limit",
        2,
        "wrong_limit",
        "continuous extension after cancellation",
        {
            "check": "limit",
            "context": ctx,
            "variable": x,
            "reference": f"({x}**2-{k * k})/({x}-{k})",
            "at": str(k),
        },
        *eq(str(2 * k), str(k)),
    )
    yield from pair(
        "refinement",
        2,
        "numerical_instability",
        "ratio of successive differences under step halving",
        {"check": "convergence", "min_order": 1},
        {"estimates": [k + 4, k + 1, k + 0.25]},
        {"estimates": [k, k + 1, k + 4]},
    )
    yield from pair(
        "derivation",
        3,
        "plausible_invalid_intermediate",
        "a correct last line cannot rescue a false middle one",
        {
            "check": "derivation",
            "context": ctx,
            "problem": "Expand and collect",
            "expression": f"({x}+{k})**2",
        },
        *(
            {
                "steps": [
                    {
                        "previous": f"({x}+{k})**2",
                        "result": f"{x}**2+{c}*{x}+{k * k}",
                        "transformation": "expand",
                        "justification": "binomial",
                    },
                    {
                        "previous": f"{x}**2+{c}*{x}+{k * k}",
                        "result": f"{k * k}+{2 * k}*{x}+{x}**2",
                        "transformation": "simplify",
                        "justification": "collect",
                    },
                ]
            }
            for c in (2 * k, k)
        ),
    )
    # Unscored obligations: insufficient precision or explicitly out-of-grammar functions.
    yield Case(
        "resolution",
        3,
        "roundoff",
        None,
        "epsilon exceeds requested tolerance",
        {
            "check": "residual",
            "values": [0, k * 1e-21],
            "precision": "float32",
            "tolerance": 1e-14,
        },
    )
    yield Case(
        "unsupported",
        3,
        "undeclared_operator",
        None,
        "the function has no definition",
        identity | {"reference": f"unknown({x})", "candidate": str(k)},
    )


def cases(seed, held_out):
    rng = random.Random(seed)
    values = rng.sample(
        range(31, 250) if held_out else range(3, 30), TEST_GROUPS if held_out else DEV_GROUPS
    )
    rows = [row for k in values for row in group(k, rng, held_out)]
    rng.shuffle(rows)
    return rows


def digest(items):
    data = json.dumps(items, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def freeze(seed):
    result = {
        "version": VERSION,
        "development_seed": DEV_SEED,
        "blind_seed_sha256": digest(seed),
    }
    seen = set()
    for split, rows in [("development", cases(DEV_SEED, False)), ("blind", cases(seed, True))]:
        hashes = {digest(row.claim) for row in rows}
        if hashes & seen or len(hashes) != len(rows):
            raise ValueError("claim duplication")
        seen.update(hashes)
        result[split] = {"count": len(rows), "sha256": digest([asdict(row) for row in rows])}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed_file", type=Path)
    parser.add_argument("--create", action="store_true")
    args = parser.parse_args()
    if args.create:
        with args.seed_file.open("x") as f:
            f.write(str(secrets.randbits(128)))
    print(json.dumps(freeze(int(args.seed_file.read_text())), indent=2))
