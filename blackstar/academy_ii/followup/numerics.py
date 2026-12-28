"""Account for fitted-weight error, forward roundoff and nearest-even decisions."""

import math
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as Q
from statistics import fmean

import torch

from ...generalization.arithmetic import ArithmeticUnits
from ...generalization.manifest import file_sha
from ..report import unpack
from .inference import raw_table

HEADS = ("product", "decrement")
SYSTEMS = ("original", "crossed", "linear")
TERMS = ("coefficient", "degree", "offset", "bias")


@dataclass(frozen=True)
class Formula:
    multiply: tuple
    add: tuple

    def exact(self, key):
        """Apply the two fitted maps in Q with the exact stored binary coefficients."""
        x = (*key, 1)
        p = math.prod(1 + w * (v - 1) for w, v in zip(self.multiply, x, strict=True))
        d = sum(w * v for w, v in zip(self.add, x, strict=True))
        return p, d

    def components(self, key):
        """Signed contributions to d − (n − 1), excluding forward rounding."""
        ideal = (0, 1, 0, -1)
        return tuple(
            (w - target) * v for w, target, v in zip(self.add, ideal, (*key, 1), strict=True)
        )


def formulas(summary, fits, seed):
    result = {}
    for name in ("original", "crossed"):
        w = fits[f"units_{name}-{seed}"]["weights"]
        result[name] = Formula(tuple(map(Q, w["multiply"])), tuple(Q(v) for (v,) in w["add"]))
    result["linear"] = Formula(
        result["original"].multiply, tuple(map(Q, summary["linear_control"]["weights"]))
    )
    return result


def check_table(directory, files, seed, mode, inputs, rules):
    """Recompute every saved scalar from the locked weights and the declared input set."""
    key = f"{mode}-{seed}.json.gz"
    path = directory / key
    if file_sha(path) != files[key]:
        raise ValueError("numerical log changed")
    data = unpack(path)
    models = {}
    for name in SYSTEMS[:2]:
        rule = rules[name]
        model = ArithmeticUnits()
        model.load_state_dict(
            {
                "multiply": torch.tensor(list(map(float, rule.multiply)), dtype=torch.float32),
                "add": torch.tensor(list(map(float, rule.add)), dtype=torch.float32)[:, None],
            }
        )
        models[name] = model.eval()
    if raw_table(inputs, models, list(map(float, rules["linear"].add))) != data:
        raise ValueError("numeric predictions disagree with stored weights or inputs")
    return {tuple(row["input"]): {k: tuple(row[k]) for k in SYSTEMS} for row in data}


def residual(value, rational, truth):
    """All boundary comparisons precede conversion to floats for the summary."""
    raw = Q(value)
    error = raw - truth
    weight_error = rational - truth
    roundoff = raw - rational
    if weight_error + roundoff != error:
        raise ArithmeticError("residual identity failed")
    margin = Q(1, 2) - abs(error)
    ok = round(raw) == truth
    ideal_ok = round(rational) == truth
    return {
        "signed_error": float(error),
        "absolute_error": float(abs(error)),
        "margin": float(margin),
        "weight_error": float(weight_error),
        "absolute_weight_error": float(abs(weight_error)),
        "roundoff": float(roundoff),
        "absolute_roundoff": float(abs(roundoff)),
        "correct": int(ok),
        "rational_correct": int(ideal_ok),
        "exact_integer": int(error == 0),
        "rounding_rescue": int(ok and error != 0),
        "tie": int(raw.denominator == 2),
        "target_boundary": int(margin == 0),
        "near_boundary": int(abs(margin) <= Q(1, 20)),
        "decision_flip": int(round(raw) != round(rational)),
        "roundoff_lost": int(ideal_ok and not ok),
        "roundoff_gained": int(ok and not ideal_ok),
    }


def measure(case, values, formula):
    problem = case.item.problem
    ((degree, coefficient),) = problem.target
    target = int(coefficient), degree
    key = problem.params
    if Formula((1, 1, 0, 0), (0, 1, 0, -1)).exact(key) != target:
        raise ValueError("fixed arithmetic failed to reconstruct the independent derivative")
    exact = formula.exact(key)
    errors = {
        name: residual(v, z, t)
        for name, v, z, t in zip(HEADS, values, exact, target, strict=True)
    }
    terms = formula.components(key)
    if sum(terms) != exact[1] - degree:
        raise ArithmeticError("decrement attribution failed")
    return {
        "joint": int(all(e["correct"] for e in errors.values())),
        "rational_joint": int(all(e["rational_correct"] for e in errors.values())),
        "terms": dict(zip(TERMS, map(float, terms), strict=True)),
        **errors,
    }


def summarize(items):
    table = {
        "n": len(items),
        "joint": sum(v["joint"] for v in items),
        "rational_joint": sum(v["rational_joint"] for v in items),
        "mean_decrement_terms": {k: fmean(v["terms"][k] for v in items) for k in TERMS},
    }
    for name in HEADS:
        sub = [v[name] for v in items]
        totals = {}
        for metric, example in sub[0].items():
            values = [x[metric] for x in sub]
            if isinstance(example, int):
                totals[metric] = sum(values)
            else:
                totals["mean_" + metric] = fmean(values)
                if metric.startswith("absolute_"):
                    totals["max_" + metric] = max(values)
        totals["min_margin"] = min(v["margin"] for v in sub)
        table[name] = totals
    return table


def numeric_groups(cases):
    """Select just one x/canonical view per true operand triple."""
    groups = defaultdict(list)
    for i, c in enumerate(cases):
        if c.item.split == "parameter":
            groups["parameter"].append(i)
        elif c.item.problem.variable == "x" and c.order == "canonical":
            n = c.item.problem.params[1]
            groups["all"].append(i)
            groups[c.offset].append(i)
            groups[f"cell/{c.width}/{c.band}/{c.offset}"].append(i)
            groups[f"degree/{c.width}/{n}/{c.offset}"].append(i)
            if c.width == 3 and c.band == "unseen":
                groups["central_" + c.offset].append(i)
    if len({cases[i].item.problem.params for i in groups["all"]}) != len(groups["all"]):
        raise ValueError("replicated arithmetic inputs")
    return groups


def audit(cases, groups, table, formula, system):
    results = {
        i: measure(cases[i], table[cases[i].item.problem.params][system], formula)
        for i in groups["parameter"] + groups["all"]
    }
    summary = {
        group: summarize([results[i] for i in subset]) for group, subset in groups.items()
    }
    indicators = {
        level: {i: results[i]["decrement"]["correct"] for i in groups["central_" + level]}
        for level in ("base", "wide")
    }
    return summary, indicators
