"""Bounded answer grading and paired diagnostics. No model receives these records."""

import ast
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import mean

from ..generalization.grading import coefficients
from .audit import DIAGNOSTICS
from .holdout import PUBLIC

OUTCOMES = ("verified", "mismatch", "invalid", "unterminated", "unsupported", "abstain")


@dataclass(frozen=True)
class Grade:
    outcome: str
    exact: bool = False
    value: tuple | None = None

    @property
    def ok(self):
        return int(self.outcome == "verified")


def grade(r, pred):
    """Use exact rational coefficient arithmetic independent of label construction."""
    text = pred.text
    if pred.failure is not None:
        if text is not None or pred.failure not in ("invalid", "unterminated", "abstain"):
            raise ValueError("inconsistent failure status")
        return Grade(pred.failure)
    if not isinstance(text, str) or not text.strip() or any(ch in text for ch in "#\\\r\n"):
        return Grade("invalid")
    if len(text) > 256 or not text.isascii():
        return Grade("unsupported")
    try:
        ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError):
        return Grade("invalid")
    # Scalar responses cannot depend on a symbol, even for a renamed equation.
    variable = "" if r.family in ("linear", "add", "multiply") else r.problem.variable
    truth = coefficients(r.answer, variable, "real")
    if truth is None:
        raise ValueError("ungradable reference")
    value = coefficients(text, variable, "real")
    if value is None:
        return Grade("unsupported")
    return Grade("verified" if value == truth else "mismatch", text == r.answer, value)


def operation_metrics(records):
    items = [(r.problem, p, g) for r, p, g in records if r.family == "power"]
    if not items:
        return {}
    counts = Counter(monomials=len(items), product=0, decrement=0, joint=0)
    for problem, p, g in items:
        a, n, b = problem.params
        # Components in the rendered answer are credited only if gradeable.
        if g.value and len(g.value) == 1:
            d, c = g.value[0]
            counts.update(product=int(c == a * n), decrement=int(d == n - 1), joint=g.ok)
        if p.fields is not None:
            f = p.fields
            values = (
                f.coefficient == a,
                f.degree == n,
                f.offset == b,
                f.variable == problem.variable,
            )
            counts.update(
                tag_attempts=1,
                readable=int(f.complete),
                correct_fields=int(all(values)),
                correct_fields_and_answer=int(all(values)) * g.ok,
            )
            counts.update(
                {
                    name: int(v)
                    for name, v in zip(("coefficient", "degree", "offset", "variable"), values)
                }
            )
        if p.raw is not None:
            c, d = p.raw
            counts.update(
                raw=1,
                rounded_product=int(round(c) == a * n),
                rounded_decrement=int(round(d) == n - 1),
                product_absolute_error=abs(c - a * n),
                decrement_absolute_error=abs(d - (n - 1)),
            )
    if counts["raw"]:
        for field in ("product", "decrement"):
            counts[field + "_mae"] = counts.pop(field + "_absolute_error") / counts["raw"]
    return dict(counts)


def count(records):
    outcomes = Counter(g.outcome for _, _, g in records)
    by_group = defaultdict(list)
    by_target = defaultdict(list)
    for r, _, g in records:
        by_group[r.group].append(g.ok)
        by_target[r.problem.target].append(g.ok)
    return {
        "n": len(records),
        "exact": sum(g.exact for _, _, g in records),
        **{k: outcomes[k] for k in OUTCOMES},
        "prompt_accuracy": outcomes["verified"] / len(records),
        "groups": len(by_group),
        "all_correct_groups": sum(all(v) for v in by_group.values()),
        "group_accuracy": mean(mean(v) for v in by_group.values()),
        "distinct_targets": len(by_target),
        "target_accuracy": mean(mean(v) for v in by_target.values()),
        **operation_metrics(records),
    }


def paired(records, anchors):
    counts = Counter(n=len(records))
    for r, p, g in records:
        source, original = anchors[r.anchor]
        if r.group != source.group or r.problem.target != source.problem.target:
            raise ValueError("invalid pair")
        counts.update(
            anchor_correct=original.ok,
            view_correct=g.ok,
            both_correct=original.ok * g.ok,
            lost=original.ok * (1 - g.ok),
            gained=(1 - original.ok) * g.ok,
            both_gradable=int(original.value is not None and g.value is not None),
            consistent=int(g.value is not None and original.value == g.value),
        )
    return {
        **counts,
        "consistency": counts["consistent"] / len(records),
        "both_accuracy": counts["both_correct"] / len(records),
        "conditional_consistency": counts["consistent"] / counts["both_gradable"]
        if counts["both_gradable"]
        else None,
    }


def summarize(rows, predictions):
    if not rows or len(rows) != len(predictions) or len({r.id for r in rows}) != len(rows):
        raise ValueError("expected one prediction per unique prompt")
    groups = defaultdict(list)
    anchors = {}
    for r, p in zip(rows, predictions, strict=True):
        g = grade(r, p)
        groups[r.split].append((r, p, g))
        if r.split in PUBLIC:
            groups["public"].append((r, p, g))
        if r.split in ("parameter", "blind"):
            anchors[r.id] = r, g
    result = {}
    for split, records in groups.items():
        families = defaultdict(list)
        for entry in records:
            families[entry[0].family].append(entry)

        def table(items, split=split):
            score = count(items)
            if split in DIAGNOSTICS:
                score["paired"] = paired(items, anchors)
            return score

        subgroups = {k: table(group) for k, group in families.items()}
        result[split] = {
            **table(records),
            "families": subgroups,
            "family_macro": mean(m["prompt_accuracy"] for m in subgroups.values()),
            "family_macro_exact": mean(m["exact"] / m["n"] for m in subgroups.values()),
        }
    return result
