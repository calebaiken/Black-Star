"""Recount sealed trial receipts and optionally recheck every graded candidate."""

import argparse
from collections import Counter
from pathlib import Path

from ..geometry.records import publish, read
from .domains import partitions
from .ir import Candidate, identifier
from .model import ARMS
from .study import CONTROLS, MODES, SEEDS, assess, summarize
from .verify import Status, verify


def archive(run, root):
    outcome = read(run / "outcome.json")
    if outcome["stage"] != "final":
        raise ValueError("expected a completed final run")
    root.mkdir(parents=True, exist_ok=False)
    rows = []
    for d in ("A", "B"):
        for seed in SEEDS:
            for method in (*CONTROLS, *ARMS):
                rows.extend(read(run / f"{d}-{seed}-{method}.json.gz"))
    publish(root / "trials.json.gz", rows)
    for name in ("manifest.json", "fits.json.gz", "summary.json.gz", "outcome.json"):
        publish(root / name, read(run / name))
    publish(root / "archive.json", {"trials_sha256": identifier(rows)})


def recount(root, *, regrade=False):
    cases = {d: {c.key: c for c in partitions(d)["final"]} for d in ("A", "B")}
    expected = {
        (d, k, m, a, s, b)
        for d, by_key in cases.items()
        for k in by_key
        for m in MODES
        for a in (*CONTROLS, *ARMS)
        for s in SEEDS
        for b in ("count", "clock")
    }
    rows = read(root / "trials.json.gz")
    if identifier(rows) != read(root / "archive.json")["trials_sha256"]:
        raise ValueError("trial digest mismatch")
    marks = Counter()
    for r in rows:
        d, k, m, a, s, b = (
            r[key] for key in ("domain", "key", "mode", "method", "seed", "budget")
        )
        expected.remove((d, k, m, a, s, b))
        case = cases[d][k]
        proposals = r["proposals"]
        if (
            len(proposals) > r["submitted"]
            or r["submitted"] > 8
            or case.family != r["family"]
            or len({tuple(p["terms"]) for p in proposals}) != len(proposals)
        ):
            raise ValueError("invalid case, submission count or duplicate proposal")
        hits = []
        planted = False
        for i, p in enumerate(proposals, 1):
            c = Candidate(d, tuple(p["terms"]))
            status = Status(p["status"])
            if p["planted"] != (c == case.truth) or p["novelty_review"] != "unreviewed":
                raise ValueError("incorrect construction or novelty record")
            if regrade and status != Status.timeout and verify(case.system, c).status != status:
                raise ValueError("symbolic regrade mismatch")
            marks[status.value] += 1
            if status == Status.symbolically_verified and (
                b == "count" or p["elapsed_s"] <= 0.050
            ):
                hits.append(i)
                planted |= c == case.truth
        first = max(hits[0], r["work"]["screened"]) if hits else None
        if (r["hit"], r["planted_hit"], r["first_hit"], r["capped_cost"]) != (
            bool(hits),
            planted,
            first,
            first or 9,
        ):
            raise ValueError("candidate evidence disagrees with case scores")
    if expected:
        raise ValueError("missing trials")
    summary = summarize(rows)
    decision = assess(summary)
    if (
        summary != read(root / "summary.json.gz")
        or decision != read(root / "outcome.json")["decisions"]
    ):
        raise ValueError("recount disagrees with reported outcomes")
    fits = read(root / "fits.json.gz")
    for d in cases:
        for seed in SEEDS:
            subset = [x for x in fits if (x["domain"], x["seed"]) == (d, seed)]
            if {x["method"] for x in subset} != set(ARMS) or len(subset) != len(ARMS):
                raise ValueError("incomplete fit group")
            for key in ("initial_digest", "batch_digest", "steps", "examples", "parameters"):
                if len({x[key] for x in subset}) != 1:
                    raise ValueError("unmatched training budgets or initialization")
    return {
        "trials": len(rows),
        "statuses": dict(marks),
        "criteria": {k: v["passes"] for k, v in decision.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--from-run", type=Path, help="create a fresh compact archive")
    parser.add_argument("--regrade", action="store_true")
    args = parser.parse_args()
    if args.from_run:
        archive(args.from_run, args.root)
    print(recount(args.root, regrade=args.regrade))
