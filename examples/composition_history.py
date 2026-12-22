"""Reconstruct prior derivative polynomials and masked layouts for the pre-fit exclusion."""

import argparse
import hashlib
import json
import re
from pathlib import Path

from blackstar.academy_ii.data import development
from blackstar.academy_ii.holdout import held_out
from blackstar.composition.algebra_data import layout
from blackstar.generalization import dataset, partition, probes, width_data
from blackstar.generalization.grading import coefficients
from blackstar.geometry.records import publish, read
from blackstar.transfer import partitions


def archive(path, record, key):
    expected = read(Path(record))[key]
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("external history differs from its published commitment")
    for line in data.splitlines():
        r = json.loads(line)
        yield r["prompt"], r["answer"], "real"


def historical(academy: Path, followup: Path):
    transfer = partition.release("results/v05/final.seed")
    sources = {
        "dynamics": partitions(),
        "transfer": partition.public_rows() + transfer + dataset.paired_views(transfer),
        "probes": probes.probes(probes.configuration()),
        "width": width_data.release(Path("results/v05/width.seed")),
        "academy": development() + held_out(),
    }
    groups = {
        k: [(r.prompt, r.answer, getattr(r, "domain", "real")) for r in rows]
        for k, rows in sources.items()
    }
    groups["blind"] = archive(
        academy / "blind.jsonl", "results/academy_ii/blind_commitment.json", "sha256"
    )
    for p in ("A", "B"):
        groups[p] = archive(
            followup / p / "panel.jsonl",
            f"results/academy_ii_followup/panel_{p}.json",
            "rows_sha256",
        )
    counts = {}
    known = set()
    shapes = set()
    for k, rows in groups.items():
        counts[k] = 0
        for prompt, answer, domain in rows:
            if not prompt.startswith("diff "):
                continue
            counts[k] += 1
            shapes.add(layout(prompt))
            (variable,) = set(re.findall("[a-z]", prompt[5:]))
            for text in (prompt[5:], answer):
                values = coefficients(text, variable, domain)
                if values is None:
                    raise ArithmeticError(f"cannot normalize prior polynomial {text}")
                known.add(tuple((str(n), str(c)) for n, c in values))
    return {
        "derivative_rows": counts,
        "layouts": sorted(shapes),
        "polynomials": [list(map(list, row)) for row in sorted(known)],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("academy", type=Path, help="directory containing blind.jsonl")
    parser.add_argument("followup", type=Path, help="parent of A and B")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    data = historical(args.academy, args.followup)
    print(data["derivative_rows"], len(data["polynomials"]))
    publish(args.out, data)
