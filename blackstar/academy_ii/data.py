"""The training process constructs only the public development catalogue."""

import random
from itertools import product

from .problems import row

DATA_SEED = 23018
DEGREES = (2, 3, 4, 5, 6)
ROOTS = tuple(range(70, 85, 2))
SUMS = tuple(i for i in range(20, 60) if i % 5)
FAMILIAR = tuple(i for i in range(110, 158) if i % 6 != 5)


def summands(total, seed):
    pairs = [(a, total - a) for a in range(40) if a < total - a < 40]
    random.Random(f"summands/{seed}/{total}").shuffle(pairs)
    return pairs


def coefficients(seed):
    # Latin diagonals cover each marginal before reusing any coefficient pair.
    rng = random.Random(f"linear/{seed}")
    a, b, diagonals = (rng.sample(range(1, 11), 10) for _ in range(3))
    return [(u, b[(j + d) % 10]) for d in diagonals for j, u in enumerate(a)]


def powers(n, seed):
    pool = list(FAMILIAR)
    random.Random(f"power/{seed}").shuffle(pool)
    offset = DEGREES.index(n) * 8
    return pool[offset:] + pool[:offset]


def equation(split, a, b, root):
    return row(split, f"solve {a}*x+{b}={a * root + b}", str(root))


def derivative(split, a, n, b):
    return row(split, f"diff {a}*x**{n}+{b}", f"{a * n}*x**{n - 1}")


def development(seed=DATA_SEED):
    """160 prompts per training family. No calls to a held-out generator."""
    rows = []
    for s in SUMS:
        for i, (a, b) in enumerate(summands(s, seed)[:6]):
            rows.append(row("train" if i < 5 else "validation", f"{a}+{b}", str(s)))
    for i, (a, b) in enumerate(coefficients(seed)[:24]):
        rows.extend(equation("train" if i < 20 else "validation", a, b, r) for r in ROOTS)
    for n in DEGREES:
        pool = powers(n, seed)
        rows.extend(derivative("train", a, n, b) for a, b in product(pool[:16], (0, 3)))
        rows.extend(derivative("validation", a, n, 3) for a in pool[16:20])
    return rows


def trace(r):
    """Verified training hints appear only after the answer stop token."""
    if r.split != "train":
        raise ValueError("traces are training supervision only")
    p = r.problem
    if r.family == "add":
        a, b = p.params
        return f"{r.answer}-{b}={a}"
    if r.family == "linear":
        a, b, c = p.params
        return f"{c}-{b}={c - b};{c - b}/{a}={r.answer}"
    a, n, _ = p.params
    return f"{a}*{n}={a * n};{n}-1={n - 1}"


def alternate(r):
    """A fixed, label-preserving commutation. Also used by one training control."""
    p = r.problem
    if r.family == "add":
        a, b = p.params
        return f"{b}+{a}"
    if r.family == "linear":
        left, right = r.prompt.removeprefix("solve ").split("=")
        return f"solve {right}={left}"
    a, n, b = p.params
    return f"diff x**{n}*{a}+{b}"
