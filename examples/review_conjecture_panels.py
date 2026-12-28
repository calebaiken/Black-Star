"""Publish full-benchmark denominators and compact, independently regraded proposal evidence."""

import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from blackstar.conjecture.ir import Candidate, identifier
from blackstar.conjecture.panel_metrics import summarize
from blackstar.conjecture.panel_models import exposed, setting
from blackstar.conjecture.panel_report import csv_table
from blackstar.conjecture.panel_run import DESIGN, registered
from blackstar.conjecture.panel_verify import grade
from blackstar.conjecture.panels import restore
from blackstar.geometry.records import publish, read
from examples.qualify_panels import signatures


def review(root, target):
    _, static = registered(DESIGN)
    cases = {
        e.uid: e
        for e in [*static, *(restore(r) for r in read(root / "challenge.json")["examples"])]
    }
    receipts = read(root / "report/trace_index.json")
    rows = read(root / "report/instance_metrics.json.gz")
    target.mkdir(parents=True, exist_ok=False)
    for filename, subset, keys in (
        (
            "full_benchmark.csv",
            [r for r in rows if r["split"].startswith("S")],
            ("domain", "method", "budget"),
        ),
        ("by_split.csv", rows, ("domain", "method", "budget", "split")),
    ):
        csv_table(target / filename, summarize(subset, keys))
    del rows

    @lru_cache(maxsize=100000)
    def check(uid, terms, fraction):
        e = cases[uid]
        obs = (
            exposed(e.observation, setting("half_observations"))
            if fraction == 2
            else e.observation
        )
        return grade(e.system, obs, Candidate(e.domain, terms))

    counted = []
    checked = 0
    found = defaultdict(set)
    for f in sorted((root / "trials").glob("*.json.gz")):
        trials = read(f)
        if receipts[f.name.removesuffix(".json.gz")] != identifier(trials):
            raise ValueError(f"trial receipt changed: {f.name}")
        for t in trials:
            uid = t["id"]
            for p in t["events"]:
                if p[2] in ("verified", "refuted", "late_grade"):
                    prefix, stress, valid = check(
                        uid, tuple(p[0]), setting(t["method"]).fraction
                    )
                    if (prefix, stress) != (p[3], p[4]) or (
                        p[2] != "late_grade" and valid != (p[2] == "verified")
                    ):
                        raise ValueError(f"independent regrade disagrees for {uid}")
                    checked += 1
                    if p[2] == "verified":
                        found[uid].add(tuple(p[0]))
            if t["cap"]:
                counted.append(
                    {k: t[k] for k in ("id", "domain", "method", "seed", "cap", "pool_scored")}
                    | {"events": [p[:8] for p in t["events"]]}
                )
    publish(target / "count_evidence.json.gz", counted)
    publish(
        target / "regrade.json",
        {
            "graded_emissions_checked": checked,
            "distinct_grades": check.cache_info().misses,
            "verified_programs_by_example": {k: sorted(v) for k, v in sorted(found.items())},
        },
    )
    publish(target / "replay_signatures.json", signatures(root))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.run, args.output)
