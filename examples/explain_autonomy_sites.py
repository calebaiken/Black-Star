"""Decompose frozen derivative errors with integer polynomials. No executor or model imports."""

import argparse
import ast
import csv
import json
import math
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import audit_autonomy_groups as audit
from .regrade_algebra import _dual, _parse
from .repeat_composition import digest, read, require

RULES = {ast.Add: 1, ast.Sub: 2, ast.Mult: 3, ast.Pow: 4}
CATEGORIES = (
    "no_answer",
    "wrong",
    "canonical",
    "inactive_only",
    "active_exact",
    "dead_path",
    "cancellation",
)


def residuals(tree, program, x):
    """Return (value, derivative, predicted derivative, local errors, weighted terms)."""
    steps = iter(program)

    def visit(node):
        if isinstance(node, ast.Name):
            return x, 1, 1, [], []
        if isinstance(node, ast.Constant):
            require(type(node.value) is int and 2 <= node.value <= 6, "literal bound")
            return node.value, 0, 0, [], []
        require(isinstance(node, ast.BinOp) and type(node.op) in RULES, "site grammar")
        expand, rule, left, right = next(steps)
        require(
            all(type(v) is int and v in (0, 1) for v in (left, right, expand))
            and type(rule) is int
            and rule in (0, RULES[type(node.op)]),
            "invalid decoded instruction",
        )
        a, da, ha, local_a, weighted_a = visit(node.left)
        b, db, hb, local_b, weighted_b = visit(node.right)
        if isinstance(node.op, ast.Pow):
            require(isinstance(node.right, ast.Constant) and b in (2, 3), "exponent")
            value, u, v = a**b, b * a ** (b - 1), 0
        elif isinstance(node.op, ast.Mult):
            value, u, v = a * b, b, a
        elif isinstance(node.op, ast.Add):
            value, u, v = a + b, 1, 1
        else:
            value, u, v = a - b, 1, -1
        truth = u * da + v * db
        if rule == 0:
            require(not (expand or left or right), "inconsistent stop")
            intercept, s, t = 0, 0, 0
        elif rule == 4:
            require(not right and (left or not expand), "invalid exponent binding")
            intercept, s, t = (0, u, 0) if expand else (left * u, 0, 0)
        else:
            require(expand == left * right, "inconsistent binary instruction")
            intercept, s, t = 0, left * u, right * v
        error = intercept + s * da + t * db - truth
        pred = intercept + s * ha + t * hb
        terms = [error] + [s * y for y in weighted_a] + [t * y for y in weighted_b]
        require(pred - truth == sum(terms), "residual identity")
        return value, truth, pred, [error, *local_a, *local_b], terms

    record = visit(tree)
    require(next(steps, None) is None, "extra instructions")
    return record


@lru_cache(maxsize=4096)
def classify(text, answer, program):
    tree = _parse(text)
    canonical = tuple(map(tuple, audit.plan_labels(tree)))
    require(len(program) == len(canonical) > 0, "program length")
    source, target, hole = audit.fingerprint(text)
    require(hole is None and len(program) <= 9, "outside audit")
    (name,) = {t.id for t in ast.walk(tree) if isinstance(t, ast.Name)}
    output = _parse(answer)
    wrong = False
    errors, live = set(), set()
    for i, x in enumerate(audit.GRID):
        a, b, c, local, terms = residuals(tree, program, x)
        y, _, degree = _dual(output, name, x)
        require(
            a == source[i] and b == target[i] and c == y and degree <= 24,
            "polynomial disagreement",
        )
        wrong |= c != b
        errors.update(j for j, e in enumerate(local) if e)
        live.update(j for j, e in enumerate(terms) if e)
    if wrong:
        category = "wrong"
    elif program == canonical:
        category = "canonical"
    elif not errors:
        changes = [t for t, q in zip(canonical, program, strict=True) if q != t]
        category = "inactive_only" if all(t[1] == 0 for t in changes) else "active_exact"
    else:
        category = "cancellation" if live else "dead_path"
    return category, program[0][0] - canonical[0][0], sorted(errors), sorted(live)


def recount(work, stage, abstentions=None):
    folder = audit.PUBLIC / "sites" / stage / "review"
    queries = [item for pair in audit.locked(work, "sites", stage, "test") for item in pair]
    manifest = read(folder / "inference.json.gz")
    analysis = read(folder / "analysis.json")
    require(
        digest({k: r["outputs_sha256"] for k, r in manifest.items()})
        == analysis["outputs_sha256"],
        "foreign ledger",
    )
    with (folder / "per_seed.csv").open(encoding="utf8", newline="") as handle:
        table = {(r["arm"], int(r["seed"])): r for r in csv.DictReader(handle)}
    examples, jobs = {}, {}
    for key, record in sorted(manifest.items()):
        arm, seed = (
            ("exact", 0) if key == "exact" else (key.split("-")[0], int(key.split("-")[1]))
        )
        scores = table.pop((arm, seed))
        rows = read(work / "sites" / stage / "predictions" / (key + ".json.gz"))["outputs"]
        require(digest(rows) == record["outputs_sha256"], "changed predictions")
        counts = Counter({k: 0 for k in CATEGORIES})
        for j, (item, row) in enumerate(zip(queries, rows, strict=True)):
            counts["expressions"] += 1
            if row["answer"] is None:
                counts["no_answer"] += 1
                counts["status_" + row["status"]] += 1
                if abstentions is not None:
                    abstentions.setdefault(stage, {}).setdefault(
                        arm, {"job": key, "index": j, "text": item["text"], **row}
                    )
                continue
            code = tuple(map(tuple, row["program"]))
            category, change, errors, live = classify(item["text"], row["answer"], code)
            counts[category] += 1
            if category != "wrong":
                counts["equivalent"] += 1
                if change:
                    counts["root_insertions" if change > 0 else "root_omissions"] += 1
            examples.setdefault(arm, {}).setdefault(
                category,
                {
                    "job": key,
                    "index": j,
                    "text": item["text"],
                    "answer": row["answer"],
                    "program": row["program"],
                    "nonzero_local": errors,
                    "nonzero_at_root": live,
                },
            )
        require(sum(counts[k] for k in CATEGORIES) == len(rows), "partition")
        for column, kind in (
            ("joint", "canonical"),
            ("abstention", "no_answer"),
            ("wrong", "wrong"),
            ("equivalent", "equivalent"),
            ("verified", "equivalent"),
        ):
            require(
                math.isclose(float(scores[column]), counts[kind] / len(rows), abs_tol=1e-12),
                column,
            )
        jobs[key] = dict(counts)
    require(not table, "missing seed")
    return {"jobs": jobs, "examples": examples, "points": len(audit.GRID)}


def run(work, abstentions=None):
    return {stage: recount(work, stage, abstentions) for stage in ("pilot", "confirm")}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument(
        "--abstentions", type=Path, help="Separate first examples without a derivative"
    )
    args = cli.parse_args()
    missing = {}
    result = json.dumps(run(args.work, missing), indent=2, sort_keys=True)
    if args.abstentions:
        with args.abstentions.open("x", encoding="utf8", newline="\n") as target:
            target.write(json.dumps(missing, sort_keys=True) + "\n")
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as target:
            target.write(result + "\n")
    else:
        print(result)
