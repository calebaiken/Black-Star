"""A finite curriculum with withheld coefficients and separate unseen forms."""

from dataclasses import dataclass
from itertools import product

import sympy as sp


@dataclass(frozen=True)
class Problem:
    family: str
    prompt: str
    answer: str
    derivation: str
    split: str


def problems() -> list[Problem]:
    """Validate all labels independently before they can enter a training batch."""
    rows = []
    x = sp.Symbol("x")

    def add(family, prompt, answer, derivation, split, verified):
        if not verified:
            raise ValueError(f"bad label for {prompt}")
        rows.append(Problem(family, prompt, str(answer), derivation, split))

    def partition(a, b):
        return "test" if (a * 3 + b) % 7 == 0 else "train"

    for a in range(20):
        for b in range(a, 20):
            s = a + b
            add("add", f"{a}+{b}", s, f"{s}-{b}={a}", partition(a, b), s - b == a)
    for a, b in product(range(1, 10), range(10)):
        for root in range(10):
            c = a * root + b
            add(
                "linear",
                f"solve {a}*x+{b}={c}",
                root,
                f"x=({c}-{b})/{a}",
                partition(a, b),
                sp.Rational(c - b, a) == root,
            )
        for n in range(2, 9):
            power = a * n
            answer = f"{power}*x**{n - 1}"
            add(
                "power",
                f"diff {a}*x**{n}+{b}",
                answer,
                f"d(x**{n})/dx={n}*x**{n - 1}",
                partition(a, b) if n <= 6 else "extrapolation",
                sp.diff(a * x**n + b, x) == power * x ** (n - 1),
            )
    for a, b in product(range(1, 10), repeat=2):
        s = a * b
        add("multiply", f"{a}*{b}", s, f"{s}/{a}={b}", "challenge", sum([a] * b) == s)
        add(
            "reversed", f"solve {s}={a}*x", b, f"x={s}/{a}", "challenge", sp.Rational(s, a) == b
        )
        add(
            "quadratic",
            f"diff {a}*x**2+{b}*x",
            f"{2 * a}*x+{b}",
            "differentiate both terms",
            "challenge",
            sp.diff(a * x**2 + b * x, x) == 2 * a * x + b,
        )
    return rows
