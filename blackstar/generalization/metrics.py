"""Exact, symbolic, operation and gate diagnostics. All primary rows stay in denominators."""

import re
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import mean, stdev

from .dataset import TESTS
from .grading import coefficients
from .interfaces import Query, emit, verdict

TRACES = (
    "trace_decoded",
    "trace_operands",
    "trace_product",
    "trace_decrement",
    "trace_consistent",
    "trace_complete",
)


def trace_metrics(row, kind, text):
    """Check arithmetic self-consistency separately from using the right operands."""
    counts = Counter(traces=1)
    number = r"(-?[0-9]{1,8})"
    pattern = (
        number + r"\*" + number + "=" + number + ";" + number + "-1=" + number
        if kind == "derivation"
        else ",".join([number] * 5)
    )
    match = re.fullmatch(pattern, text or "")
    if not match:
        return counts
    values = list(map(int, match.groups()))
    a, n = values[:2]
    if kind == "derivation":
        p, m, d = values[2:]
        supplied = m == n
    else:
        b, p, d = values[2:]
        supplied = b == Fraction(row.offset)
    operands = supplied and a == Fraction(row.coefficient) and n == Fraction(row.degree)
    consistent = p == a * n and d == n - 1 and (kind != "derivation" or supplied)
    counts.update(
        trace_decoded=1,
        trace_operands=int(operands),
        trace_product=int(p == Fraction(row.coefficient) * Fraction(row.degree)),
        trace_decrement=int(d == Fraction(row.degree) - 1),
        trace_consistent=int(consistent),
        trace_complete=int(consistent and operands),
    )
    return counts


def score_row(row, prediction):
    text = prediction.text
    query = Query(row.prompt, row.domain)
    truth = coefficients(row.answer, row.variable, row.domain)
    if not truth:
        raise ValueError("ungradable reference")
    actual = coefficients(text, row.variable, row.domain)
    decision = verdict(query, text)
    exact = text == row.answer
    equivalent = actual == truth
    verified = decision == "VERIFIED"
    counts = Counter(
        n=1,
        produced=int(text is not None),
        valid=int(actual is not None),
        exact=int(exact),
        equivalent=int(equivalent),
        verified=int(verified),
        accepted_mismatch=int(verified and not equivalent),
        correct_unverified=int(equivalent and not verified),
    )
    if prediction.route:
        counts["route_" + prediction.route] = 1
    if row.family == "monomial":
        counts["monomials"] = 1
        if prediction.trace_kind:
            counts.update(trace_metrics(row, prediction.trace_kind, prediction.trace))
        ((target_degree, target_product),) = truth
        if actual and len(actual) == 1:
            n, c = actual[0]
            counts.update(
                product=int(c == target_product),
                decrement=int(n == target_degree),
                assembled=int(emit(c, n, row.variable) == text),
                numeric_pair=int(c == target_product and n == target_degree),
            )
        if prediction.fields is not None:
            fields = prediction.fields
            correct = {
                name: int(str(getattr(fields, name)) == getattr(row, name))
                for name in ("coefficient", "degree", "offset", "variable")
            }
            counts.update(correct)
            counts.update(
                fields=1,
                readable=int(fields.complete),
                parse=int(all(correct.values())),
                joint=int(all(correct.values()) and exact and verified),
            )
        if prediction.raw is not None:
            p, d = prediction.raw
            counts.update(
                raw=1,
                product_absolute_error=abs(p - float(target_product)),
                decrement_absolute_error=abs(d - float(target_degree)),
                rounded_product=int(round(p) == target_product),
                rounded_decrement=int(round(d) == target_degree),
                rounded_joint=int(round(p) == target_product and round(d) == target_degree),
            )
    return counts, decision


def summarize(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError("prediction count mismatch")
    by_split = defaultdict(Counter)
    verdicts = defaultdict(Counter)
    paired = defaultdict(Counter)
    anchors = {}
    for r, p in zip(rows, predictions):
        if r.split == "combination":
            anchors[r.derivative] = coefficients(p.text, r.variable, r.domain)
    for row, pred in zip(rows, predictions):
        values, outcome = score_row(row, pred)
        groups = [row.split]
        if row.split in TESTS:
            groups += ["test", "mono_test" if row.family == "monomial" else "structural_test"]
        for group in groups:
            by_split[group].update(values)
            verdicts[group][outcome] += 1
        if row.split.startswith("paired_"):
            expected = anchors[row.derivative]
            actual = coefficients(pred.text, row.variable, row.domain)
            correct = expected == coefficients(row.derivative, "x", row.domain)
            paired[row.split].update(
                n=1,
                anchor_correct=int(correct),
                invariant=int(actual is not None and actual == expected),
                joint_correct=int(correct and values["equivalent"]),
                lost=int(correct and not values["equivalent"]),
                gained=int(not correct and values["equivalent"]),
            )
    return {"scores": dict(by_split), "verdicts": dict(verdicts), "paired": dict(paired)}


def stats(values):
    return {
        "values": values,
        "mean": mean(values),
        "sd": stdev(values) if len(values) > 1 else None,
    }


def paired(values, controls):
    if len(values) != len(controls):
        raise ValueError("unpaired seeds")
    return stats([a - b for a, b in zip(values, controls)])


def rate(counts, metric):
    if metric.startswith("rounded_") and not counts.get("raw"):
        return None
    denominator = "n"
    if metric in {
        "product",
        "decrement",
        "assembled",
        "numeric_pair",
        "rounded_product",
        "rounded_decrement",
        "rounded_joint",
    }:
        denominator = "monomials"
    elif metric in {
        "coefficient",
        "degree",
        "variable",
        "offset",
        "parse",
        "joint",
        "readable",
    }:
        denominator = "fields"
    elif metric in TRACES:
        denominator = "traces"
    elif metric.endswith("_absolute_error"):
        denominator = "raw"
    elif metric == "selective_accuracy":
        return counts["equivalent"] / counts["produced"] if counts["produced"] else None
    if not counts.get(denominator):
        return None
    return counts.get(metric, 0) / counts[denominator]
