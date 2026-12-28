"""Paired representations, isolated field repairs and the full E × N × J table."""

from collections import defaultdict
from dataclasses import replace
from functools import lru_cache

import numpy as np

from ...generalization.interfaces import Fields, emit, exact_arithmetic
from ..metrics import OUTCOMES, grade
from ..predictions import Answer
from .inference import operands
from .numerics import SYSTEMS

ROLES = ("coefficient", "degree", "offset", "variable")
OUTPUTS = ("E", *(s + "_" + k for s in SYSTEMS for k in ("N", "J")))
PAIRED = (*ROLES, "readable", "correct_fields", *OUTPUTS)


def render(fields, values):
    """Use the original integer renderer and its abstention bound."""
    if values is None or max(map(abs, values)) > 10**9:
        return None
    p, d = map(round, values)
    return emit(p, d, fields.variable)


@lru_cache(maxsize=32768)
def assess(row, text):
    result = grade(row, Answer(text, None if text is not None else "abstain"))
    if result.ok != result.exact:
        raise ValueError("unexpected noncanonical representation from integer renderer")
    return result


def trial(c, f, copied, supplied):
    """One prediction. Repairs use exact arithmetic after the predictions are frozen."""
    row = c.item
    key = row.problem.params
    truth = Fields(*key, row.problem.variable)
    read = operands(f)
    exact = assess(row, exact_arithmetic(f))
    checks = {k: int(getattr(f, k) == getattr(truth, k)) for k in ROLES}
    m = {**checks, "correct_fields": int(f == truth), "readable": int(f.complete)}
    m["multiple_field_errors"] = int(sum(checks.values()) < 3)
    for k, correct in checks.items():
        m["missing_" + k] = int(getattr(f, k) is None)
        m["only_wrong_" + k] = int(not correct and sum(checks.values()) == 3)
        repaired = replace(f, **{k: getattr(truth, k)})
        after = exact if correct else assess(row, exact_arithmetic(repaired))
        m["repair_" + k] = after.ok
        m["rescue_" + k] = after.ok * (1 - exact.ok)
        m["disrupt_" + k] = exact.ok * (1 - after.ok)
    grades = {"E": exact}
    for s in SYSTEMS:
        numeric = assess(row, render(truth, supplied[key][s]))
        joint = assess(row, render(f, copied[read][s] if read is not None else None))
        grades[s + "_N"] = numeric
        grades[s + "_J"] = joint
        cell = 4 * exact.ok + 2 * numeric.ok + joint.ok
        for j in range(8):
            m[f"{s}_{j:03b}"] = int(j == cell)
        if f == truth and (not exact.ok or numeric != joint):
            raise ValueError("equal operands must produce equal responses")
    for k, g in grades.items():
        m[k] = g.ok
        m[k + "_fields_and_answer"] = m["correct_fields"] * g.ok
        for kind in OUTCOMES:
            if kind != "verified":
                m[k + "_" + kind] = int(g.outcome == kind)
    return m, {k: g.value for k, g in grades.items()}


def index(cases):
    """Indexes into the shuffled array. Pairing holds every non-intervened axis fixed."""
    cells = defaultdict(list)
    by_group = defaultdict(list)
    ids = {}
    for i, c in enumerate(cases):
        if c.item.split == "parameter":
            cells["parameter"].append(i)
            continue
        if c.item.split != "factorial":
            raise ValueError("expected derivative controls")
        n = c.item.problem.params[1]
        v = c.item.problem.variable
        key = c.key, c.width, n, c.offset, c.order, v
        if key in ids:
            raise ValueError("duplicate factorial coordinate")
        ids[key] = i
        by_group[c.item.group].append(i)
        cells["all"].append(i)
        for level, value in (
            ("band", c.band),
            ("degree", n),
            ("width", c.width),
            ("offset", c.offset),
            ("order", c.order),
            ("variable", v),
        ):
            cells[f"{level}/{value}"].append(i)
        cells[f"cell/{c.width}/{c.band}/{c.offset}/{c.order}/{v}"].append(i)
        if c.base:
            cells["base"].append(i)
        if c.width == 3 and c.band == "unseen" and c.order == "canonical" and v == "x":
            cells["central_" + c.offset].append(i)
    if len(by_group) != 288 or any(len(v) != 24 for v in by_group.values()):
        raise ValueError("expected 288 complete derivative groups")

    pairs = defaultdict(list)
    for (a, w, n, b, o, v), i in ids.items():
        if v == "x":
            pairs["rename"].append((i, ids[a, w, n, b, o, "y"]))
        if o == "canonical":
            pairs["commute"].append((i, ids[a, w, n, b, "commuted", v]))
        if o == "commuted":
            pairs["combine"].append((i, ids[a, w, n, b, "joint", v]))
        if o == "joint":
            pairs["brackets"].append((i, ids[a, w, n, b, "brackets", v]))
        if b == "base":
            for alternative in ("swap", "wide"):
                pairs[alternative].append((i, ids[a, w, n, alternative, o, v]))
        if b == "swap" and 4 <= n <= 6:
            pairs["exchange"].append((i, ids[a, w, n + 3, b, o, v]))
        if w == 3:
            pairs["width"].append((i, ids[a, 4, n, b, o, v]))
    return dict(cells), dict(pairs), list(by_group.values())


def transitions(pairs, signals, values, comparable):
    left, right = np.asarray(pairs).T
    original, after = signals[left], signals[right]
    both = original * after
    result = {"pairs": len(pairs)}
    for j, name in enumerate(PAIRED):
        result[name] = {
            "both": int(both[:, j].sum()),
            "lost": int((original - both)[:, j].sum()),
            "gained": int((after - both)[:, j].sum()),
        }
    if comparable:
        # Distinct unsupported answers and two abstentions never count as agreement.
        for name in OUTPUTS:
            supported = [
                (values[i][name], values[j][name])
                for i, j in pairs
                if values[i][name] is not None and values[j][name] is not None
            ]
            result[name].update(
                both_gradeable=len(supported), consistent=sum(x == y for x, y in supported)
            )
    return result


def summarize(cases, layout, reads, copied, supplied):
    cells, pairs, groups = layout
    metrics, values = zip(
        *(trial(c, f, copied, supplied) for c, f in zip(cases, reads, strict=True))
    )
    names = list(metrics[0])
    x = np.array([list(m.values()) for m in metrics], dtype=np.int8)
    scores = {
        k: {"n": len(ii), **dict(zip(names, x[ii].sum(0).tolist(), strict=True))}
        for k, ii in cells.items()
    }
    signals = x[:, [names.index(k) for k in PAIRED]]
    group = signals[groups]
    all_views = {
        k: {
            "groups": len(groups),
            "any": int(group[:, :, j].any(axis=1).sum()),
            "all": int(group[:, :, j].all(axis=1).sum()),
        }
        for j, k in enumerate(PAIRED)
    }
    effects = {
        name: transitions(p, signals, values, name not in ("exchange", "width"))
        for name, p in pairs.items()
    }
    indicators = {i: metrics[i]["correct_fields"] for i in cells["central_base"]}
    return {"cells": scores, "pairs": effects, "groups": all_views}, indicators
