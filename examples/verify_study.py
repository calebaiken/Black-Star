"""Score frozen claims. Development is the default. The blind run requires the seed."""

import argparse
import json
import time
import tracemalloc
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from blackstar.sentinel_v3 import check
from blackstar.verification import UNITS, verify
from examples.adversaries import DEV_SEED, VERSION, cases, digest

REJECT = {
    "CONTRADICTED",
    "INCOMPLETE_SOLUTION",
    "EXTRANEOUS_SOLUTION",
    "DOMAIN_VIOLATION",
    "DIMENSIONALLY_INCONSISTENT",
}


def legacy(claim):
    kind = claim["check"]
    ctx = claim.get("context", {})
    units = ctx.get("symbols", {"x": "1"})
    if kind not in ("identity", "derivative", "primitive") or ctx.keys() - {
        "symbols",
        "nonzero",
    }:
        return "UNSUPPORTED"
    if any(u not in UNITS for u in units.values()):
        return "UNSUPPORTED"
    return verify(
        claim["candidate"],
        claim["reference"],
        {s: UNITS[u].dimension for s, u in units.items()},
        nonzero=ctx.get("nonzero", ()),
        operation=kind,
        variable=claim.get("variable", "x"),
    ).outcome


def verdict(claim):
    return check(claim).outcome.value


def ratio(a, b):
    return a / b if b else None


def metrics(records):
    """Unknown examples have no oracle validity label. They contribute only to abstention."""
    known = [(row.valid, v) for row, v in records if row.valid is not None]
    counts = Counter(
        (valid, "accept" if v == "VERIFIED" else "reject" if v in REJECT else "abstain")
        for valid, v in known
    )
    tp, fp = counts[True, "accept"], counts[False, "accept"]
    tn, fn = counts[False, "reject"], counts[True, "reject"]
    decisions = tp + tn + fp + fn
    valid = sum(label for label, _ in known)
    invalid = len(known) - valid
    unknown = len(records) - len(known)
    abstained = sum(v != "VERIFIED" and v not in REJECT for _, v in records)
    return {
        "count": len(records),
        "valid": valid,
        "invalid": invalid,
        "unknown": unknown,
        "correct_acceptance": ratio(tp, valid),
        "false_acceptance": ratio(fp, invalid),
        "false_rejection": ratio(fn, valid),
        "correct_rejection": ratio(tn, invalid),
        "coverage": ratio(decisions, len(known)),
        "selective_accuracy": ratio(tp + tn, decisions),
        "abstention": ratio(abstained, len(records)),
        "unknown_abstention": ratio(abstained - (len(known) - decisions), unknown),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "outcomes": dict(sorted(Counter(v for _, v in records).items())),
    }


def score(rows, checker):
    tracemalloc.start()
    cpu = time.process_time()
    start = time.perf_counter()
    records = [(r, checker(r.claim)) for r in rows]
    elapsed = time.perf_counter() - start
    cpu = time.process_time() - cpu
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    result = {
        "overall": metrics(records),
        "wall_seconds": elapsed,
        "cpu_seconds": cpu,
        "claims_per_second": len(rows) / elapsed,
        "peak_traced_python_bytes": peak,
        "outcome_sha256": digest([v for _, v in records]),
    }
    for column in ("operation", "difficulty", "corruption"):
        grouped = defaultdict(list)
        for row, v in records:
            grouped[str(getattr(row, column))].append((row, v))
        result[column] = {key: metrics(group) for key, group in sorted(grouped.items())}
    result["errors"] = [
        i
        for i, (r, v) in enumerate(records)
        if (r.valid is True and v in REJECT) or (r.valid is False and v == "VERIFIED")
    ]
    return result


def run(split, seed_file=None):
    manifest = json.loads(Path("results/v04/verification_freeze.json").read_text())
    if split == "development":
        seed = DEV_SEED
    elif split == "blind" and seed_file:
        seed = int(seed_file.read_text())
        if digest(seed) != manifest["blind_seed_sha256"]:
            raise ValueError("wrong seed")
    else:
        raise ValueError("select development or supply the blind seed file")
    rows = cases(seed, split == "blind")
    sha = digest([asdict(r) for r in rows])
    if VERSION != manifest["version"] or sha != manifest[split]["sha256"]:
        raise ValueError("frozen case hash mismatch")
    return {
        "generator": VERSION,
        "seed": str(seed),
        "split": split,
        "sha256": sha,
        "v2": score(rows, legacy),
        "v3": score(rows, verdict),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("development", "blind"), default="development")
    parser.add_argument("--seed-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    data = run(args.split, args.seed_file)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(data, f, allow_nan=False, sort_keys=True)
        f.write("\n")
    for version in ("v2", "v3"):
        print(version, data[version]["overall"], data[version]["wall_seconds"])
