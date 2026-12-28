"""Follow-up on shift recognition. All example and target groups are new."""

import random
import re
from collections import defaultdict
from itertools import product

from ..generalization.interfaces import OTHER, VARIABLE, A, B, N
from ..generalization.partition import sha
from ..nano import T, prompt_ids
from .algebra_data import layout
from .design import STAGES, Study
from .expressions import parse
from .proof_data import _history, canonical
from .readers import copy_roles

INNER = ("v*v", "v+v")
OUTER = ("", *INNER)
TRAIN = [*product(INNER, OUTER, [0]), *product(INNER, [""], [1])]
TEST = {
    "seen": list(product(INNER, INNER, [0])),
    "combo": list(product(INNER, INNER, [1])),
    "novel": list(product(["v*v*v"], INNER, [0, 1])),
}


def _source(h, j, shift, order, values, v):
    a, n, b = values

    def bind(x, y, op, flip):
        return f"({y}{op}{x})" if flip else f"({x}{op}{y})"

    first, second = divmod(order % 4, 2)
    base = f"({h})"
    if shift:
        base = bind(base, f"({b})", "+", first)
    expr = bind(f"({a})", base + f"**{n}", "*", second)
    if not shift:
        expr = bind(expr, f"({b})", "+", first)
    if j:
        expr = bind(f"({j})", expr, "*", first)
    expr = expr.replace("v", v)
    return f"diff ({expr})" if order >= 4 else "diff " + expr


def _tags(prompt, values, v, shift, outer):
    labels = {str(n): k for n, k in zip(values, (A, N, B), strict=True)}
    labels[v] = VARIABLE
    tags = [shift] + [OTHER] * len(T.encode("diff "))
    for piece in re.findall(r"-?\d+|\*\*|.", prompt[5:]):
        tags.extend([labels.get(piece, OTHER)] * len(T.encode(piece)))
    tags.append(outer)
    reading = copy_roles(prompt, tags)
    f = reading.fields
    if (f.coefficient, f.degree, f.offset, f.variable) != (*values, v) or len(
        prompt_ids(prompt)
    ) > 64:
        raise ValueError("label alignment")
    return tags


def _prior():
    used, layouts = _history()
    study = Study("proof")
    for stage in STAGES:
        rows = study.data(stage, "test")
        for part in study.data(stage, "development").values():
            rows.extend(part)
        for row in rows:
            used.add(tuple(map(tuple, row["reference"])))
            layouts.add(layout("diff " + row["source"]))
    return used, layouts


def _row(rng, which, shape, i, used):
    h, j, s = shape
    order = (0, 3) if which == "train" else (4, 7) if which == "validation" else (1, 2)
    var = "x" if which in ("train", "validation") else "z"
    for _ in range(100):
        a, b = rng.sample(range(1100, 4500), 2)
        n = rng.randint(2, 5)
        values = (rng.choice([-a, a]), n, rng.choice([-b, b]))
        text = _source(h, j, s, order[i % 2], values, var)
        poly = canonical(text[5:], var)
        derivative = tuple((str(int(k) - 1), str(int(k) * int(c))) for k, c in poly if int(k))
        if {poly, derivative}.isdisjoint(used):
            used.update((poly, derivative))
            break
    else:
        raise ArithmeticError("canonical exclusion budget")
    return {
        "group": sha(poly)[:20],
        "template": [h, j, s],
        "prompt": text,
        "input_key": sha(poly),
        "derivative_key": sha(derivative),
        "fields": dict(
            zip(
                ("coefficient", "degree", "offset", "variable"),
                map(str, (*values, var)),
                strict=True,
            )
        ),
        "shift": s,
        "product": int(bool(j)),
        "tags": _tags(text, values, var, s, int(bool(j))),
    }


def design(plan):
    old, prior_layouts = _prior()
    total = len(old)
    shapes, layouts = defaultdict(set), defaultdict(set)
    records = {}
    for stage, options in plan["stages"].items():
        rng = random.Random(options["draw"])
        panels = {}
        for role, patterns in {"train": TRAIN, "validation": TRAIN, **TEST}.items():
            n = options.get("per_" + role, options["per_test"])
            rows = [_row(rng, role, shape, i, old) for shape in patterns for i in range(n)]
            panels[role] = rows
            layouts[role].update(layout(x["prompt"]) for x in rows)
            shapes[role].update(parse(x["prompt"][5:]).key(abstract=True) for x in rows)
        dev = {k: panels.pop(k) for k in ("train", "validation")}
        records[stage + "_development"] = dev
        records[stage + "_test"] = panels
        banks = {}
        count = len(dev["train"])
        size = plan["training"]["batch"]
        steps = options.get("steps", plan["training"]["steps"])
        if (steps * size) % count:
            raise ValueError("incomplete exposure")
        for seed in options["seeds"]:
            g = random.Random(f"local-{seed}")
            bank = [
                i for _ in range(steps * size // count) for i in g.sample(range(count), count)
            ]
            banks[str(seed)] = [bank[j : j + size] for j in range(0, len(bank), size)]
        records[stage + "_banks"] = banks
    if len(set.union(*layouts.values())) != sum(map(len, layouts.values())) or any(
        prior_layouts & layouts[k] for k in TEST
    ):
        raise ValueError("reused test layout")
    if (
        not shapes["seen"] <= shapes["train"]
        or shapes["combo"] & shapes["train"]
        or (shapes["novel"] & (shapes["train"] | shapes["combo"]))
    ):
        raise ValueError("unexpected commutative input overlap")
    return records, {
        "prior_keys": total,
        "new_distinct_input_and_derivative_keys": len(old) - total,
        "layouts": {k: len(v) for k, v in layouts.items()},
        "trees": {k: len(v) for k, v in shapes.items()},
    }
