"""Compare emitted verdicts with exact Euler exponents or independently differentiated SymPy polynomials."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import sympy as sp

from blackstar.conjecture.ir import Candidate
from blackstar.conjecture.panel_verify import wedge
from blackstar.conjecture.panels import ATOMS, affine_key, euler, program_terms
from blackstar.discovery.data import validate
from blackstar.geometry.records import publish, read


def regrade(root, out):
    cases = {e.uid: e for e in validate(read(root / "dataset.json.gz")) if e.split == "test"}
    sessions = {r["session"]: r["id"] for r in read(root / "per_instance.json.gz")}
    reviewed = Counter()
    categories = Counter()
    x, y = sp.symbols("x y")
    tables = {}
    for uid, e in cases.items():
        if e.domain == "A":
            tables[uid] = euler(e.system)
        else:
            u, v = (sum(c * x**i * y**j for i, j, c in f) for f in (e.system.dx, e.system.dy))
            # At most ten basis derivatives of degree <= 15 per published field.
            basis = [x**i * y**j for i, j in ATOMS["B"]]
            tables[uid] = [
                sp.Poly(h.diff(x) * u + h.diff(y) * v, x, y).as_dict() for h in basis
            ]
    last = None
    cache = {}
    independent = {}
    with gzip.open(root / "proposals.jsonl.gz", "rt") as stream:
        for line in stream:
            r = json.loads(line)
            uid = sessions[r["session"]]
            e = cases[uid]
            if last != uid:
                cache.clear()
                last = uid
            for t, status, _ in r["events"]:
                if status in ("duplicate", "late", "invalid"):
                    reviewed[status] += 1
                    continue
                word = tuple(t)
                if word not in cache:
                    if e.domain == "A":
                        ok = tables[uid] == program_terms(Candidate("A", word))
                    else:
                        residual = Counter()
                        for a in word:
                            if a > 0:
                                residual.update(tables[uid][a - 1])
                            else:
                                residual.subtract(tables[uid][-a - 1])
                        ok = not any(residual.values())
                    cache[word] = ok
                if cache[word] != (status == "verified"):
                    raise ValueError(f"verdict disagreement at {uid} {word}")
                reviewed[status] += 1
                if status == "verified":
                    terms = program_terms(Candidate(e.domain, word))
                    planted = (
                        terms == e.target
                        if e.domain == "A"
                        else affine_key(terms) == affine_key(e.target)
                    )
                    independent[uid, word] = (
                        e.domain,
                        "planted"
                        if planted
                        else "independent"
                        if wedge(terms, e.target)
                        else "dependent_alternative",
                    )
    for d, relation in independent.values():
        categories[d + "_" + relation] += 1
    publish(
        out,
        {
            "checks": reviewed,
            "distinct_programs_by_relationship": categories,
            "sessions": len(sessions),
            "partition_reference": "exact finite Euler exponents",
            "field_reference": "SymPy monomial derivatives and exact polynomial coefficient sums",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    regrade(a.archive, a.output)
