"""Post-study comparison with a finite, exhaustive integer oracle.

The oracle uses integer arithmetic alone. Multiplying by x-c or squaring gives
a monic quadratic with |linear| <= 6, |constant| <= 8. Cauchy's bound puts
all its roots in |x| <= 9. Check the original domain and unsquared sign.
"""

import argparse
import hashlib
import json
import time
from collections import Counter, defaultdict
from itertools import combinations_with_replacement, product
from pathlib import Path

VERSION = "integer-sets-1"
GRID = range(-2, 3)
POINTS = range(-9, 10)
DOMAINS = {
    "integer": ({}, lambda x: True),
    "positive": ({"positive": ["x"]}, lambda x: x > 0),
    "negative": ({"negative": ["x"]}, lambda x: x < 0),
    "nonnegative": ({"nonnegative": ["x"]}, lambda x: x >= 0),
    "nonpositive": ({"nonpositive": ["x"]}, lambda x: x <= 0),
    "nonzero": ({"nonzero": ["x"]}, lambda x: x != 0),
    "exclude_one": ({"nonzero": ["x-1"]}, lambda x: x != 1),
}


def families():
    """Yield source, complete integer solution set, and inadmissible extra point."""
    for name, (_, allowed) in DOMAINS.items():
        xs = [x for x in POINTS if allowed(x)]
        for a, b in combinations_with_replacement(GRID, 2):
            for c, d in product(GRID, repeat=2):
                source = f"(x-({a}))*(x-({b}))/(x-({c}))={d}"
                roots = [x for x in xs if x != c and (x - a) * (x - b) == d * (x - c)]
                yield "rational", name, source, roots, c
        for m, k, b in product((-2, -1, 1, 2), GRID, GRID):
            # A nonzero slope and |k| <= 2 guarantee that any nonempty real-root
            # domain on one of these integer half-lines intersects the grid.
            valid = [x for x in xs if m * x + k >= 0]
            if not valid:
                continue
            source = f"sqrt(({m})*x+({k}))=x-({b})"
            squared = [x for x in valid if m * x + k == (x - b) ** 2]
            roots = [x for x in squared if x >= b]
            extra = next((x for x in squared if x < b), b - 1)
            yield "principal_root", name, source, roots, extra


def claims():
    for kind, name, source, roots, extra in families():
        variants = [("VERIFIED", roots), ("EXTRANEOUS_SOLUTION", [*roots, extra])]
        if roots:
            variants.append(("INCOMPLETE_SOLUTION", roots[:-1]))
        for expected, submitted in variants:
            yield (
                kind,
                name,
                expected,
                {
                    "check": "solution_set",
                    "context": {"domain": "integer", **DOMAINS[name][0]},
                    "reference": source,
                    "solutions": list(map(str, submitted)),
                },
            )


def audit(check):
    """Keep full mismatches. Distinguish abstentions from incorrect classifications."""
    by_family, by_domain = defaultdict(Counter), defaultdict(Counter)
    errors, totals = [], Counter()
    sha = hashlib.sha256()
    start = time.perf_counter()
    for kind, domain, expected, item in claims():
        line = json.dumps([expected, item], sort_keys=True, separators=(",", ":"))
        sha.update((line + "\n").encode())
        report = check(item)
        actual = report.outcome.value
        if actual == expected:
            status = "match"
        elif actual in ("UNSUPPORTED", "INCONCLUSIVE", "ASSUMPTION_DEPENDENT"):
            status = "abstained"
        else:
            status = "mismatch"
        if status != "match":
            errors.append({"claim": item, "expected": expected, "report": report.to_dict()})
        for counter in (by_family[kind], by_domain[domain], totals):
            counter[expected] += 1
            counter[status] += 1
    return {
        "version": VERSION,
        "scope": "Post-study enumeration on a finite coefficient grid. No new blind split.",
        "sha256": sha.hexdigest(),
        "wall_seconds": time.perf_counter() - start,
        "totals": totals,
        "by_family": by_family,
        "by_domain": by_domain,
        "exceptions": errors,
    }


if __name__ == "__main__":
    from blackstar.sentinel_v3 import check

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh result path")
    result = audit(check)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, indent=2, sort_keys=True, allow_nan=False)
        file.write("\n")
    print(result["totals"], result["sha256"], result["wall_seconds"])
