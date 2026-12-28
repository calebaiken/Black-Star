"""Independently bound the rounded decrement and its dependence on irrelevant inputs.

Use only integers after converting each stored binary coefficient to a dyadic
rational. These exploratory contrasts cover the same finite support as the
original bound. They do not add new observations to either evaluation panel.
"""

import argparse
import json
import math
import struct
from collections import Counter
from pathlib import Path

from .audit_academy_followup import read
from .audit_academy_order import digest


def integers(weights):
    """Represent the binary32 dot product coefficients with one power-of-two denominator."""
    if len(weights) != 4 or any(
        not math.isfinite(w) or abs(w) > 1 or struct.unpack("f", struct.pack("f", w))[0] != w
        for w in weights
    ):
        raise ValueError("expected four bounded binary32 coefficients")
    parts = [w.as_integer_ratio() for w in weights]
    common = max(b for _, b in parts)
    if common > 2**64:
        raise ValueError("outside the normal-range argument")
    return [a * (common // b) for a, b in parts], common


def decision(coefficients, denominator, a, n, b):
    """Return the target verdict and, when fully enclosed, the actual rounded integer."""
    u, v, w, c = coefficients
    terms = a * u, n * v, b * w, c
    total = sum(terms)
    uncertainty = 14 * sum(map(abs, terms))

    def margin(integer):
        # Clear denominators in 1/2 - |residual| versus gamma_7 * sum(|terms|).
        return (denominator - 2 * abs(total - integer * denominator)) * (2**24 - 7)

    gap = margin(n - 1)
    outcome = (
        "correct" if gap > uncertainty else "wrong" if gap < -uncertainty else "unresolved"
    )
    # Ties and enclosures touching a half-integer leave the integer unresolved,
    # even when both possible neighbours are known to be wrong.
    nearest = (2 * total + denominator) // (2 * denominator)
    return outcome, nearest if margin(nearest) > uncertainty else None


def transitions(pairs):
    counts = Counter(
        pairs=0, unresolved=0, both_correct=0, same_wrong=0, lost=0, gained=0, different_wrong=0
    )
    for left, right, truth in pairs:
        counts["pairs"] += 1
        if left is None or right is None:
            counts["unresolved"] += 1
        elif left == right:
            counts["both_correct" if left == truth else "same_wrong"] += 1
        elif left == truth:
            counts["lost"] += 1
        elif right == truth:
            counts["gained"] += 1
        else:
            counts["different_wrong"] += 1
    counts["changed"] = counts["lost"] + counts["gained"] + counts["different_wrong"]
    return counts


def certify(weights, reference):
    # With these selectors the output on [a,n,b,1] is a*n. All intermediates
    # are exactly representable on this support, including the largest product.
    selectors = weights["multiply"]
    integers(selectors)
    if selectors[:3] != [1, 1, 0] or not reference["product_identity"]:
        raise ValueError("multiplication identity not established")
    scaled = integers([w for (w,) in weights["add"]])
    counts = Counter(correct=0, wrong=0, unresolved=0)
    swaps = [7, 8, 9, 4, 5, 6, 4, 5, 6]
    values = {}
    for width, start in ((3, 210), (4, 2010)):
        for n, alternate in enumerate(swaps, 4):
            for level, b in (("base", 3), ("swap", alternate), ("wide", 314)):
                cell = reference["cells"][f"{width}/{n}/{level}"]
                observed = Counter()
                for a in range(start, start + 80):
                    outcome, integer = decision(*scaled, a, n, b)
                    observed[outcome] += 1
                    values[a, n, level] = integer
                if any(cell[k] != observed[k] for k in counts) or cell["product_exact"] != 80:
                    raise ValueError("integer certificate disagrees with the recorded cell")
                counts.update(observed)
    if (
        len(reference["cells"]) != 54
        or sum(counts.values()) != reference["inputs"]
        or any(counts[k] != reference["totals"][k] for k in counts)
    ):
        raise ValueError("inconsistent arithmetic totals")

    contrasts = {
        "coefficient": transitions(
            (x, values[a + 1800, n, level], n - 1)
            for (a, n, level), x in values.items()
            if a < 1000
        )
    }
    for other in ("swap", "wide"):
        contrasts[other] = transitions(
            (x, values[a, n, other], n - 1)
            for (a, n, level), x in values.items()
            if level == "base"
        )
    (wa, wn, wb, _), denominator = scaled
    return {
        "verdicts": counts,
        "unresolved_integers": sum(v is None for v in values.values()),
        "contrasts": contrasts,
        "exact_shifts": {
            "coefficient_plus_1800": 1800 * wa / denominator,
            "offset_plus_311": 311 * wb / denominator,
            "residual_degree_plus_3": 3 * (wn - denominator) / denominator,
        },
    }


def audit(records):
    fits = read(records / "training.json.gz")
    diagnostics = read(records / "diagnostics.json.gz")
    training = read(records / "training_audit.json")
    if (
        digest(training) != diagnostics["study_sha256"]
        or digest(fits) != training["fits_sha256"]
    ):
        raise ValueError("arithmetic weights or diagnostic references changed")
    counts = Counter()
    all_units = {}
    totals = {}
    for name in ("original", "crossed"):
        group = {k: Counter() for k in ("coefficient", "swap", "wide")}
        for seed in range(7, 12):
            k = f"units_{name}-{seed}"
            check = certify(fits[k]["weights"], diagnostics["integer_boxes"][k])
            all_units[k] = check
            counts.update(check["verdicts"])
            for variant, table in group.items():
                table.update(check["contrasts"][variant])
        totals[name] = group
    return {
        "stage": "post hoc",
        "study_sha256": digest(training),
        "verdicts": counts,
        "unresolved_integers": sum(c["unresolved_integers"] for c in all_units.values()),
        "contrasts": totals,
        "units": all_units,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    args = p.parse_args()
    report = audit(args.records)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print("Unresolved integers", report["unresolved_integers"])
    print(report["contrasts"])
