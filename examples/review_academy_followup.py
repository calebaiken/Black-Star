"""Review the released study with Python alone. No imports from Black Star or site packages."""

import argparse
import math
import struct
from collections import Counter
from pathlib import Path
from statistics import mean

from .audit_academy_followup import audit as recount
from .audit_academy_followup import read
from .audit_academy_order import audit as order_audit
from .audit_academy_order import digest
from .audit_academy_patterns import audit as pattern_audit
from .check_artifacts import compare

RECORDS = Path("results/academy_ii_followup")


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
    """Clear all denominators in |residual| +/- gamma_7 * sum(|terms|) versus 1/2."""
    u, v, w, c = coefficients
    terms = a * u, n * v, b * w, c
    error = abs(sum(terms) - (n - 1) * denominator)
    margin = (denominator - 2 * error) * (2**24 - 7)
    uncertainty = 14 * sum(map(abs, terms))
    if margin > uncertainty:
        return "correct"
    if margin < -uncertainty:
        return "wrong"
    return "unresolved"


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
    for width, start in ((3, 210), (4, 2010)):
        for n, alternate in enumerate(swaps, 4):
            for level, b in (("base", 3), ("swap", alternate), ("wide", 314)):
                cell = reference["cells"][f"{width}/{n}/{level}"]
                observed = Counter(decision(*scaled, a, n, b) for a in range(start, start + 80))
                if any(cell[k] != observed[k] for k in counts) or cell["product_exact"] != 80:
                    raise ValueError("integer certificate disagrees with the recorded cell")
                counts.update(observed)
    if (
        len(reference["cells"]) != 54
        or sum(counts.values()) != reference["inputs"]
        or any(counts[k] != reference["totals"][k] for k in counts)
    ):
        raise ValueError("inconsistent arithmetic totals")
    return counts


def review(records=RECORDS, external=None):
    orders = order_audit(records)
    if orders != read(records / "order_audit.json"):
        raise ValueError("schedule audit changed")
    index = read(records / "tables/index.json")
    checks = compare(records / "tables", ((k, v["sha256"]) for k, v in index["tables"].items()))
    if checks["matched"] != 4 or checks["errors"]:
        raise ValueError("CSV tables changed")
    diagnostics = read(records / "diagnostics.json.gz")
    if not orders["study_sha256"] == index["study_sha256"] == diagnostics["study_sha256"]:
        raise ValueError("inconsistent training references")
    for panel in ("A", "B"):
        report = read(records / panel / "summary.json")
        if (
            digest(report) != index["reports"][panel]
            or report["study_sha256"] != index["study_sha256"]
            or report["scores_sha256"] != digest(read(records / panel / "scores.json.gz"))
            or report["prediction_sha256"] != digest(read(records / panel / "predictions.json"))
            or report["commitment_sha256"] != digest(read(records / f"panel_{panel}.json"))
            or report["scores_sha256"] != diagnostics["panels"][panel]["scores_sha256"]
        ):
            raise ValueError("panel or score commitment changed")
    fits = read(records / "training.json.gz")
    counts = Counter()
    for name in ("original", "crossed"):
        for seed in range(7, 12):
            k = f"units_{name}-{seed}"
            counts.update(certify(fits[k]["weights"], diagnostics["integer_boxes"][k]))
    result = {"fits": orders["fits"], "tables": checks["matched"], "decrement": dict(counts)}
    if external is not None:
        primary = recount(external, records)
        if primary != read(records / "recount.json"):
            raise ValueError("raw recount differs")
        patterns = pattern_audit(external, records)
        if patterns != read(records / "pattern_audit.json"):
            raise ValueError("role or layout recount differs")
        result["external"] = primary["external"]["matched"]
        result["copies"] = sum(
            fit["copies_checked"]
            for p in patterns["panels"].values()
            for fit in p["fits"].values()
        )
        result["differences"] = {
            panel: {
                k: mean(seed["paired_differences"][k] for seed in data["by_seed"].values())
                for k in ("order", "extraction", "arithmetic")
            }
            for panel, data in primary["panels"].items()
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--external", type=Path, help="extracted external archive, outside Git")
    p.add_argument("--records", type=Path, default=RECORDS)
    report = review(**vars(p.parse_args()))
    print(
        f"{report['fits']} decoder records, {report['tables']} CSV files and both panel digests matched"
    )
    c = report["decrement"]
    print(
        f"Decrement bounds, {c['correct']} correct, {c['wrong']} wrong, {c['unresolved']} unresolved"
    )
    if "external" not in report:
        print("Raw predictions skipped. Pass --external to recount both panels.")
    else:
        print(
            f"{report['external']} archived files matched, {report['copies']} field predictions checked"
        )
        print("Mean paired differences in percentage points (literal decoder grade)")
        for panel, d in report["differences"].items():
            print(panel, "  ".join(f"{k} {100 * v:+.2f}" for k, v in d.items()))
