"""Exploratory literal-answer control for all direct decoder predictions.

Preserve each fit's complete output multiset within split and family. Under
uniform reassignment every output can land on every label with probability
1/n, including its original position. Compute the expectation exactly.
"""

import argparse
import csv
import io
import json
import re
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path
from statistics import mean

from .academy_followup_holdouts import external
from .audit_academy_followup import key, predictions, read
from .check_academy_followup import files
from .check_artifacts import compare

ROOT = Path("results/academy_ii_followup")
DECODERS = {
    f"{arch}_{order}_{rate}"
    for arch, order, rate in product(
        ("small", "nano", "rotary"),
        ("shuffle", "strict", "replay", "reverse"),
        ("flat", "start", "cosine"),
    )
}
COLUMNS = ("panel", "fit", "split", "family", "n", "eligible", "exact", "matching_pairs")
SUPPORT = {
    ("parameter", "add"): (46, 23),
    ("parameter", "linear"): (96, 8),
    ("parameter", "power"): (25, 25),
    ("scalar_shift", "add"): (32, 16),
    ("scalar_shift", "linear"): (32, 16),
    ("factorial", "power"): (288, 288),
}


def target(text):
    """Construct direct labels from integer syntax alone, never from model output."""
    if m := re.fullmatch(r"(\d+)\+(\d+)", text, re.ASCII):
        return "add", str(sum(map(int, m.groups())))
    if m := re.fullmatch(r"solve (\d+)\*x\+(\d+)=(\d+)", text, re.ASCII):
        a, b, c = map(int, m.groups())
        if a and (c - b) % a == 0:
            return "linear", str((c - b) // a)
    if m := re.fullmatch(r"diff (\d+)\*x\*\*(\d+)\+3", text, re.ASCII):
        a, n = map(int, m.groups())
        return "power", f"{a * n}*x**{n - 1}"
    raise ValueError("unsupported direct prompt")


def references(path):
    strata = defaultdict(dict)
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        text, split = row["prompt"], row["split"]
        if split == "factorial" and not re.fullmatch(r"diff [0-9]+\*x\*\*[0-9]+\+3", text):
            continue
        family, expected = target(text)
        group = strata[split, family]
        if row["answer"] != expected or key(text) in group:
            raise ValueError("changed direct label or duplicate prompt")
        group[key(text)] = expected
    if {k: (len(v), len(set(v.values()))) for k, v in strata.items()} != SUPPORT:
        raise ValueError("direct support changed")
    return strata


def counts(labels, emitted):
    """The reassigned accuracy is matching_pairs / n**2. Failures never match."""
    n = len(labels)
    if not n or n != len(emitted):
        raise ValueError("need nonempty matched lists")
    frequency = Counter(labels)
    return (
        n,
        sum(value in frequency for value in emitted),
        sum(a == b for a, b in zip(labels, emitted, strict=True)),
        sum(frequency[value] for value in emitted),
    )


def answer(item):
    if set(item) == {"id", "text"} and isinstance(item["text"], str):
        return item["text"]
    if set(item) == {"id", "failure"} and item["failure"] in (
        "invalid",
        "unterminated",
        "abstain",
    ):
        return None
    raise ValueError("unexpected decoder output")


def recount_fit(panel, fit, strata, rows, scored):
    if set(rows) != {k for group in strata.values() for k in group}:
        raise ValueError("changed decoder IDs")
    for split, family in SUPPORT:
        group = strata[split, family]
        values = counts(list(group.values()), [answer(rows[k]) for k in group])
        original = scored[split]["families"][family]
        if (values[0], values[2]) != (original["n"], original["exact"]):
            raise ValueError("literal count disagrees")
        yield panel, fit, split, family, *values


def audit(root, records=ROOT):
    root = external(root)
    checked = compare(root, files(records, private=True))
    if checked["errors"]:
        raise ValueError("external bytes changed")
    fits = {f"{method}-{seed}" for method in DECODERS for seed in range(7, 12)}
    rows = []
    for panel in "AB":
        strata = references(root / panel / "panel.jsonl")
        data = read(records / panel / "scores.json.gz")["decoders"]
        if set(data) != fits:
            raise ValueError("incomplete decoder grid")
        for fit in sorted(fits):
            raw = predictions(root / f"logs-{panel}" / f"{fit}.jsonl")
            rows.extend(recount_fit(panel, fit, strata, raw, data[fit]))
    return rows


def render(rows):
    out = io.StringIO(newline="")
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(COLUMNS)
    writer.writerows(rows)
    return out.getvalue().encode("ascii")


def parameter_rates(rows):
    """Per-fit observed, reassigned and excess equal-family parameter rates."""
    collected = defaultdict(dict)
    for panel, fit, split, family, n, _, hits, pairs in rows:
        if split == "parameter":
            group = collected[panel, fit]
            if family in group:
                raise ValueError("duplicate parameter family")
            group[family] = Fraction(hits, n), Fraction(pairs, n * n)
    for label, cells in collected.items():
        if set(cells) != {"add", "linear", "power"}:
            raise ValueError("missing parameter family")
        observed, reassigned = map(mean, zip(*cells.values(), strict=True))
        yield *label, observed, reassigned, observed - reassigned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=Path, default=ROOT)
    options = parser.parse_args()
    rows = audit(options.external, options.records)
    with options.output.open("xb") as stream:
        stream.write(render(rows))
    print("Checked", sum(row[4] for row in rows), "literal responses")
    print("Panel fit observed reassigned excess (percentage points)")
    for panel, fit, *rates in parameter_rates(rows):
        if fit.startswith("small_") and "_flat-" in fit:
            print(panel, fit, *(f"{v * 100:.3f}" for v in map(float, rates)))
