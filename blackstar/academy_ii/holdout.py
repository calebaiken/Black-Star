"""Evaluation rows. This module is never imported by training."""

import random
from itertools import combinations, product

from .data import (
    DATA_SEED,
    DEGREES,
    FAMILIAR,
    ROOTS,
    SUMS,
    alternate,
    coefficients,
    derivative,
    equation,
    powers,
    summands,
)
from .problems import row

TEST_SEED = 23019
VIEWS = ("syntax", "rename", "offset", "expanded")
PUBLIC = ("parameter", "target", "magnitude", "degree", "composition", "family")


def paired(anchor):
    yield row("syntax", alternate(anchor), anchor.answer, anchor.id)
    if anchor.family != "add":
        yield row(
            "rename",
            anchor.prompt.replace("x", "y"),
            anchor.answer.replace("x", "y"),
            anchor.id,
        )
    if anchor.family == "power":
        a, n, _ = anchor.problem.params
        yield row("offset", f"diff {a}*x**{n}+0", anchor.answer, anchor.id)
        yield row("expanded", f"diff {a}*x**{n - 1}*x+3", anchor.answer, anchor.id)


def parameters(seed):
    for s in SUMS:
        for a, b in summands(s, seed)[6:8]:
            yield row("parameter", f"{a}+{b}", str(s))
    for a, b in coefficients(seed)[24:36]:
        for r in ROOTS:
            yield equation("parameter", a, b, r)
    for n in DEGREES:
        for a in powers(n, seed)[20:28]:
            yield derivative("parameter", a, n, 3)


def held_out(seed=DATA_SEED, test_seed=TEST_SEED):
    rng = random.Random(test_seed)
    pairs = coefficients(seed)
    anchors = list(parameters(seed))
    rows = anchors + [v for anchor in anchors for v in paired(anchor)]
    # Vary only the scalar answer for linear equations on familiar (a,b).
    for s in range(25, 56, 5):
        for a, b in summands(s, seed)[:5]:
            rows.append(row("target", f"{a}+{b}", str(s)))
    for root in range(71, 84, 2):
        for a, b in rng.sample(pairs[:20], 5):
            rows.append(equation("target", a, b, root))
    for a, n, b in product(range(113, 158, 6), DEGREES, (0, 3)):
        rows.append(derivative("target", a, n, b))

    for a, b in rng.sample(list(combinations(range(100, 400), 2)), 32):
        rows.append(row("magnitude", f"{a}+{b}", str(a + b)))
    for root in range(1001, 1033):
        a, b = rng.choice(pairs[:20])
        rows.append(equation("magnitude", a, b, root))
    for n in DEGREES:
        for a in rng.sample(range(1000, 2000), 6):
            rows.append(derivative("magnitude", a, n, 3))
    for n in (7, 8, 9):
        for a in rng.sample(FAMILIAR[:20], 12):
            rows.append(derivative("degree", a, n, 3))

    for a in rng.sample(FAMILIAR, 16):
        n, b = rng.choice(DEGREES[1:]), rng.randrange(1, 10)
        rows.append(row("composition", f"diff {a}*x**{n}+{b}*x", f"{a * n}*x**{n - 1}+{b}"))
        rows.append(row("composition", f"diff {a}*(x+{b})**2", f"{2 * a}*x**1+{2 * a * b}"))
    # No direct multiplication or integration examples in any decoder arm.
    for a, b in rng.sample(list(combinations(range(41, 69), 2)), 32):
        rows.append(row("family", f"{a}*{b}", str(a * b)))
    for c, n in rng.sample(list(product(range(80, 100), range(2, 6))), 32):
        rows.append(row("family", f"integrate {c * (n + 1)}*x**{n} C=0", f"{c}*x**{n + 1}"))
    return rows
