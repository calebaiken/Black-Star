"""Independent exact power-series oracle. No evaluator, parser or model is called."""

import random
from dataclasses import dataclass
from fractions import Fraction as Q

VERSION = "power-transfer-1"
DEV_SEED = 51037
DEGREES = (2, 3, 4, 5, 7, 8, 9, 10, 11)
VIEWS = ("variable", "constant", "reorder", "commute", "rewrite")
OOD = (
    "coefficient",
    "degree",
    "gap",
    "magnitude",
    "negative_coefficient",
    "rational_coefficient",
    "negative_power",
    "fractional_power",
)
STRUCTURAL = ("polynomial", "product", "composition", "nested", "tree")
TESTS = ("combination", *VIEWS, *OOD, *STRUCTURAL)
Series = dict[Q, Q]


@dataclass(frozen=True)
class Problem:
    split: str
    family: str
    prompt: str
    answer: str
    variable: str
    domain: str
    level: int
    function: str
    derivative: str
    # The following annotations are labels, never prompt features.
    coefficient: str | None = None
    degree: str | None = None
    offset: str | None = None


def product(a: Series, b: Series) -> Series:
    terms = {}
    for n, c in a.items():
        for k, d in b.items():
            terms[n + k] = terms.get(n + k, 0) + c * d
    return {n: c for n, c in terms.items() if c}


def power(a: Series, n: int) -> Series:
    result = {0: 1}
    for _ in range(n):
        result = product(result, a)
    return result


def render(series, variable="x"):
    """Descending powers, explicit coefficients and exponents for nonconstant terms."""
    pieces = []
    for n, c in sorted(series.items(), reverse=True):
        if not c:
            continue
        term = str(c)
        if n:
            degree = str(n) if n >= 0 and Q(n).denominator == 1 else f"({n})"
            term += f"*{variable}**{degree}"
        pieces.append(term)
    return "+".join(pieces).replace("+-", "-") or "0"


def problem(split, family, source, series, var="x", domain="real", level=3, **labels):
    derivative = {n - 1: n * c for n, c in series.items() if n and c}
    return Problem(
        split,
        family,
        "diff " + source,
        render(derivative, var),
        var,
        domain,
        level,
        render(series),
        render(derivative),
        **labels,
    )


def monomial(split, a, n, b, view=None):
    view = view or split
    v = "y" if view == "variable" else "x"
    exponent = str(n) if n >= 0 and Q(n).denominator == 1 else f"({n})"
    term = f"{a}*{v}**{exponent}"
    source = term + f"+{b}"
    if view == "reorder":
        source = f"{b}+{term}"
    elif view == "commute":
        source = f"{v}**{n}*{a}+{b}"
    elif view == "rewrite":
        source = f"{a}*({v}**{n - 1}*{v})+{b}"
    domain = "positive" if Q(n).denominator != 1 else "nonzero" if n < 0 else "real"
    level = 1 + DEGREES.index(n) // 3 if n in DEGREES else 3
    return problem(
        split,
        "monomial",
        source,
        {n: a, 0: b},
        v,
        domain,
        level,
        coefficient=str(a),
        degree=str(n),
        offset=str(b),
    )


def structure(split, a, b, c, d):
    if split == "polynomial":
        source = f"{a}*x**5+{c}*x**2+{b}"
        f = {5: a, 2: c, 0: b}
    elif split == "product":
        source = f"({a}*x**2+{c})*(x**3+{d})+{b}"
        f = product({2: a, 0: c}, {3: 1, 0: d})
        f[0] += b
    elif split == "composition":
        source = f"{a}*(x**2+{c})**3+{b}"
        f = product({0: a}, power({2: 1, 0: c}, 3))
        f[0] += b
    elif split == "nested":
        source = f"{a}*((x+{c})**2+{d})**2+{b}"
        g = power({1: 1, 0: c}, 2)
        g[0] += d
        f = product({0: a}, power(g, 2))
        f[0] += b
    elif split == "tree":
        source = f"{a}*x**3*(x+{c})**2+{b}"
        f = product({3: a}, power({1: 1, 0: c}, 2))
        f[0] = b
    else:
        raise ValueError("unknown structure")
    return problem(split, split, source, f)


def blocks():
    # Rotation keeps every coefficient represented at several training degrees.
    rng = random.Random(DEV_SEED)
    pool = list(range(26, 90))
    rng.shuffle(pool)
    for i, n in enumerate(DEGREES):
        order = pool[7 * i :] + pool[: 7 * i]
        yield n, order


def development():
    rng = random.Random(DEV_SEED + 1)
    return [
        monomial("train" if j < 36 else "validation", a, n, rng.randint(1, 9))
        for n, pool in blocks()
        for j, a in enumerate(pool[:40])
    ]


def held_out(seed):
    rng = random.Random(seed)
    rows = []

    def append(split, a, n):
        b = rng.randint(31, 60) if split == "constant" else rng.randint(1, 9)
        rows.append(monomial(split, a, n, b))

    for n, pool in blocks():
        held = pool[40:]
        rng.shuffle(held)
        for i, split in enumerate(("combination", *VIEWS)):
            for a in held[4 * i : 4 * (i + 1)]:
                append(split, a, n)
        for split, pop in (
            ("coefficient", range(90, 100)),
            ("magnitude", range(401, 801)),
            ("negative_coefficient", range(-89, -25)),
            ("rational_coefficient", [Q(2 * a + 1, 2) for a in pool]),
        ):
            for a in rng.sample(pop, 4):
                append(split, a, n)
    for split, degrees in (
        ("degree", range(12, 16)),
        ("gap", (6,)),
        ("negative_power", range(-5, -1)),
        ("fractional_power", [Q(p, 2) for p in (3, 5, 7, 9)]),
    ):
        for n in degrees:
            for a in rng.sample(range(26, 90), 36 // len(degrees)):
                append(split, a, n)
    for split in STRUCTURAL:
        for a in rng.sample(range(26, 90), 36):
            rows.append(
                structure(split, a, rng.randint(1, 9), rng.randint(1, 6), rng.randint(1, 6))
            )
    rng.shuffle(rows)
    return rows


def paired_views(test):
    """Paired nuisance changes for combination items, separate from primary endpoints."""
    result = []
    for r in test:
        if r.split == "combination":
            for view in VIEWS:
                b = int(r.offset) + (30 if view == "constant" else 0)
                result.append(
                    monomial("paired_" + view, int(r.coefficient), int(r.degree), b, view)
                )
    return result
