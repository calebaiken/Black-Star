"""Authenticate and independently reconstruct the external panels. Never imported by fitting."""

import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ..config import read
from ..data import DATA_SEED, SUMS, coefficients, development, powers, summands
from ..evaluate import external
from ..holdout import held_out
from ..problems import Row, capacity, row, validate

ROOT = Path("results/academy_ii_followup")
ORDERS = ("canonical", "commuted", "joint", "brackets")
OFFSETS = ("base", "swap", "wide")
BANDS = ("familiar", "unseen", "two_digit")
COUNTS = {
    ("parameter", "add"): 46,
    ("parameter", "linear"): 96,
    ("parameter", "power"): 25,
    ("scalar_shift", "add"): 32,
    ("scalar_shift", "linear"): 32,
    ("factorial", "power"): 6912,
}


@dataclass(frozen=True)
class Case:
    item: Row
    order: str = ""
    offset: str = ""

    @property
    def band(self):
        return BANDS[(self.item.problem.params[1] - 4) // 3]

    @property
    def width(self):
        return len(str(self.item.problem.params[0]))

    @property
    def key(self):
        return self.item.problem.params[0] % 100

    @property
    def base(self):
        return (
            self.offset == "base"
            and self.order == "canonical"
            and self.item.problem.variable == "x"
        )


def _factorial(r, parity):
    p = r.problem
    a, n, b = p.params
    suffix = a % 100
    if (
        a - suffix not in (200, 2000)
        or suffix not in range(10 + parity, 90, 2)
        or not 4 <= n <= 12
        or p.variable not in ("x", "y")
    ):
        raise ValueError("wrong factorial support")
    v = p.variable
    opposite = {4: 7, 5: 8, 6: 9, 7: 4, 8: 5, 9: 6, 10: 4, 11: 5, 12: 6}
    offsets = {3: "base", opposite[n]: "swap", 314: "wide"}
    variants = {
        f"diff {a}*{v}**{n}+{b}": "canonical",
        f"diff {v}**{n}*{a}+{b}": "commuted",
        f"diff {b}+{v}**{n}*{a}": "joint",
        f"diff {b}+({v}**{n})*{a}": "brackets",
    }
    if b not in offsets or r.prompt not in variants:
        raise ValueError("invalid view")
    return Case(r, variants[r.prompt], offsets[b])


def _support(r, parity, pairs):
    """Check membership, including the reference prompt order and exact quotas."""
    p = r.problem
    shift = r.split == "scalar_shift"
    if r.family == "power":
        a, n, b = p.params
        if (
            n not in range(2, 7)
            or a not in powers(n, DATA_SEED)[28 + parity :: 2]
            or b != 3
            or r.prompt != f"diff {a}*x**{n}+3"
        ):
            raise ValueError("power holdout outside support")
        return n
    if r.family == "add":
        a, b = p.params
        s = a + b
        if shift:
            choices = [j for j in range(40, 90) if j < s - j < 90]
            ok = s in range(113, 129) and a in choices[parity::2]
        else:
            allowed = [z for z in summands(s, DATA_SEED)[8:] if z[1] >= 20] if s in SUMS else []
            ok = 27 <= s <= 54 and (a, b) in allowed[parity::2]
        if not ok or r.prompt != f"{a}+{b}":
            raise ValueError("invalid addend or sum")
        return s
    a, b, c = p.params
    root = int(r.answer)
    pool = pairs[:20] if shift else pairs[36:]
    if (
        (a, b) not in pool[parity::2]
        or root not in (range(97, 113) if shift else range(70, 85, 2))
        or r.prompt != f"solve {a}*x+{b}={c}"
    ):
        raise ValueError("invalid equation block")
    return root if shift else (a, b)


def check(rows, panel):
    parity = ("A", "B").index(panel)
    previous = development() + held_out()
    prior_groups = {r.group for r in previous}
    prior_targets = {r.problem.target for r in previous}
    known = {r.problem.target for r in previous if r.split == "train"}
    pairs = coefficients(DATA_SEED)
    prompts = set()
    cases = []
    counts = Counter()
    factors = set()
    quotas = Counter()
    for r in rows:
        validate(r)
        kind = (r.split, r.family)
        if kind not in COUNTS or r.anchor:
            raise ValueError("unregistered family or panel")
        if r.id in prompts:
            raise ValueError("repeated prompt")
        prompts.add(r.id)
        if r.group in prior_groups:
            raise ValueError("reused mathematical group")
        target = r.problem.target
        if r.split == "parameter" and r.family != "power":
            if target not in known:
                raise ValueError("missing familiar scalar")
        elif target in prior_targets:
            raise ValueError("target should be new")
        counts[kind] += 1
        if r.split == "factorial":
            case = _factorial(r, parity)
            p = r.problem
            factors.add(
                (case.key, case.width, p.params[1], case.offset, case.order, p.variable)
            )
        else:
            unit = _support(r, parity, pairs)
            quotas[kind, unit] += 1
            case = Case(r)
        cases.append(case)
    if counts != COUNTS or len(factors) != 6912 or len({v[0] for v in factors}) != 16:
        raise ValueError("incomplete panel")
    for kind, number in counts.items():
        if kind[0] == "factorial":
            continue
        per = {"power": 5, "linear": 8, "add": 2}[kind[1]] if kind[0] == "parameter" else 2
        blocks = [n for (k, _), n in quotas.items() if k == kind]
        if blocks != [per] * (number // per):
            raise ValueError("incomplete crossed block")
    return cases, inventory(cases)


def inventory(cases):
    rows = [x.item for x in cases]
    result = {"capacity": capacity(rows)}
    for split in ("parameter", "scalar_shift", "factorial"):
        sub = [r for r in rows if r.split == split]
        result[split] = {
            "prompts": len(sub),
            "groups": len({r.group for r in sub}),
            "targets": len({r.problem.target for r in sub}),
            "families": dict(Counter(r.family for r in sub)),
        }
    return result


def disjoint(a, b):
    if {c.item.group for c in a} & {c.item.group for c in b}:
        raise ValueError("panels share mathematical groups")
    shared = {c.item.problem.target for c in a} & {c.item.problem.target for c in b}
    if len(shared) != 63 or any(any(n for n, _ in terms) for terms in shared):
        raise ValueError("unexpected shared targets")
    return {
        "shared_groups": 0,
        "shared_scalar_targets": len(shared),
        "shared_derivative_targets": 0,
    }


def load_panel(directory, panel, commitment):
    folder = external(directory)
    if (
        read(folder / "commitment.json") != commitment
        or commitment.get("panel") != panel
        or commitment.get("version") != "academy-panel-1"
    ):
        raise ValueError("wrong panel commitment")
    files = {
        "author": Path("examples/academy_followup_holdouts.py")
        .read_text(encoding="utf-8")
        .encode(),
        "key": (folder / "panel.seed").read_bytes(),
        "rows": (folder / "panel.jsonl").read_bytes(),
    }
    if any(
        hashlib.sha256(blob).hexdigest() != commitment[k + "_sha256"]
        for k, blob in files.items()
    ):
        raise ValueError("panel or author changed")
    lines = files["rows"].splitlines()
    if len(lines) != commitment["rows"] or len(lines) != sum(COUNTS.values()):
        raise ValueError("wrong panel length")
    return check([row(**json.loads(line)) for line in lines], panel)
