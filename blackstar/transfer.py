"""Frozen transfer study. All targets canonicalized over Q, including renamings."""

import random
from collections import defaultdict

import sympy as s

from .academy_v2 import record, text, x, y


def partitions(size=16):
    if not 4 <= size <= 64:
        raise ValueError("use 4..64 training coefficients per degree")
    rng = random.Random(23017)
    rows = []

    def emit(split, a, n, f, prompt, ans, var=x, level=3):
        op = s.Derivative(f, var)
        steps = (
            (f"{a}*{n}={a * n}", f"{n}-1={n - 1}")
            if split
            in (
                "train",
                "validation",
                "parameter",
                "syntax",
                "rename",
                "distractor",
                "magnitude",
                "degree",
            )
            else ()
        )
        rows.append(
            record(
                "power" if split != "family" else "integral",
                prompt,
                op,
                ans,
                op.doit(),
                split=split,
                level=level,
                steps=steps,
            )
        )

    for n in range(2, 7):
        pool = list(range(1, size + 10))
        rng.shuffle(pool)
        for i, a in enumerate(pool):
            split = (
                "train"
                if i < size
                else (
                    "validation",
                    "validation",
                    "parameter",
                    "parameter",
                    "syntax",
                    "syntax",
                    "rename",
                    "rename",
                    "distractor",
                )[i - size]
            )
            var = y if split == "rename" else x
            term = a * var**n
            prompt = f"diff {a}*{var}**{n}"
            if split == "syntax":
                prompt = f"diff (x**{n})*{a}"
            if split == "distractor":
                term += 999
                prompt += "+999"
            emit(split, a, n, term, prompt, a * n * var ** (n - 1), var, 1 + (n - 2) // 2)
        for a in (101, 207):
            emit("magnitude", a, n, a * x**n, f"diff {a}*x**{n}", a * n * x ** (n - 1))
    for a in range(2, 7):
        for n in (7, 8, 9):
            emit("degree", a, n, a * x**n, f"diff {a}*x**{n}", a * n * x ** (n - 1))
        emit(
            "depth",
            a,
            4,
            a * ((x + 1) ** 2 + 1) ** 2,
            f"diff {a}*((x+1)**2+1)**2",
            4 * a * (x + 1) * ((x + 1) ** 2 + 1),
        )
        emit("structure", a, 2, a * (x + 2) ** 2, f"diff {a}*(x+2)**2", 2 * a * (x + 2))
        emit("combination", a, 3, a * x**3 + x**2, f"diff {a}*x**3+x**2", 3 * a * x**2 + 2 * x)
        op = s.Integral(a * x**3 + x, x)
        rows.append(
            record(
                "integral",
                f"integrate {a}*x**3+x C=0",
                op,
                s.Rational(a, 4) * x**4 + x**2 / 2,
                op.doit(),
                level=3,
                assumptions=("C=0",),
                split="family",
            )
        )
    return rows


def audit(rows):
    from .sentinel import parse, ONE

    seen = defaultdict(set)
    report = {}
    for split in dict.fromkeys(r.split for r in rows):
        group = [r for r in rows if r.split == split]
        keys = {
            "prompt": [r.prompt for r in group],
            "target": [
                s.expand(
                    parse(r.answer, {"x": ONE, "y": ONE}).value.subs(
                        s.Symbol("y"), s.Symbol("x")
                    )
                )
                for r in group
            ],
        }
        info = {"count": len(group)}
        for name, values in keys.items():
            current = set(values)
            info[name + "s"] = len(current)
            info[name + "_overlap"] = len(current & seen[name])
            if current & seen[name] or len(current) != len(group):
                raise ValueError(f"leakage {split} {name}")
            seen[name].update(current)
        report[split] = info
    return report
