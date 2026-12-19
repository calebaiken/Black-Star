"""Exploratory checks added after both panels. Never refit or change reported grades."""

import argparse
import math
import re
from collections import Counter
from pathlib import Path

from ...generalization.manifest import file_sha
from ...generalization.partition import sha, write
from ..config import read
from ..diagnostics import crosscheck
from ..evaluate import external, recover
from ..metrics import grade
from ..report import unpack
from .design import ROOT, decoders, settings
from .diagnostics import boxes
from .evidence import inspect
from .inference import cohorts
from .numerics import formulas
from .panels import load_panel


def delete_terms(rule, operands):
    """Delete selected nuisance terms in the exact fitted affine map, without refitting."""
    results = {
        name: Counter(correct=0, gained=0, lost=0, changed_integer=0)
        for name in ("unchanged", "drop_a", "drop_b", "drop_both")
    }
    n = 0
    for a, degree, b, one in operands:
        n += 1
        target = degree - 1
        if one != 1:
            raise ValueError("intercept must be one")
        wa, wn, wb, bias = rule.add
        core = wn * degree + bias
        full = core + wa * a + wb * b
        original = round(full)
        for counts, value in zip(
            results.values(), (full, core + wb * b, core + wa * a, core), strict=True
        ):
            prediction = round(value)
            correct = prediction == target
            counts.update(
                correct=int(correct),
                gained=int(correct and original != target),
                lost=int(not correct and original == target),
                changed_integer=int(prediction != original),
            )
    return {"n": n, **results}


def rounding(rule, table, name):
    """Inspect each distinct triple. A copied triple can be far outside intended support."""
    counts = Counter(triples=0, product_changed=0, decrement_changed=0, guard_changed=0)
    for row in table:
        raw = row[name]
        exact = rule.exact(row["input"])
        if len(raw) != 2 or not all(map(math.isfinite, raw)):
            raise ValueError("invalid numerical pair")
        counts.update(
            triples=1,
            product_changed=int(round(raw[0]) != round(exact[0])),
            decrement_changed=int(round(raw[1]) != round(exact[1])),
            guard_changed=int((max(map(abs, raw)) > 10**9) != (max(map(abs, exact)) > 10**9)),
        )
    return counts


def witness_value(text, x):
    """Small nonnegative integer monomials only. Evaluate at x = 1 or 2, no source execution."""
    if x not in (1, 2) or not isinstance(text, str) or not 0 < len(text) <= 64:
        return None
    parts = re.split(r"(?<!\*)\*(?!\*)", text)
    if len(parts) > 6:
        return None
    value = 1
    for part in parts:
        if not re.fullmatch(r"(?:x|0|[1-9][0-9]{0,9})(?:\*\*(?:0|[1-9][0-9]?)){0,2}", part):
            return None
        # Powers associate from the right. Bound before every exponentiation.
        atoms = part.split("**")
        z = x if atoms[-1] == "x" else int(atoms[-1])
        for atom in reversed(atoms[:-1]):
            base = x if atom == "x" else int(atom)
            if z > 24 or (base == 0 and z == 0):
                return None
            z = base**z
        value *= z
    return value


def counterexample(text, reference):
    """Different values at a valid point disprove equality. Agreement is inconclusive."""
    for x in (1, 2):
        candidate = witness_value(text, x)
        label = witness_value(reference, x)
        if None not in (candidate, label) and candidate != label:
            return x
    return None


def review_decoders(rows, path, digests, config):
    """Count distinct parameter derivatives solved and investigate second-parser refusals."""
    hits = Counter({r.id: 0 for r in rows if r.split == "parameter" and r.family == "power"})
    witnesses = Counter(at_one=0, at_two=0, unresolved=0)
    for name in decoders(config):
        for seed in config["followup"]["seeds"]:
            key = f"{name}-{seed}.jsonl"
            preds = recover(path / key, digests[key], rows)
            for row, pred in zip(rows, preds, strict=True):
                g = grade(row, pred)
                if row.id in hits:
                    hits[row.id] += g.ok
                if g.outcome == "mismatch" and crosscheck(row, pred, g) == "refused_mismatch":
                    point = counterexample(pred.text, row.answer)
                    witnesses[{1: "at_one", 2: "at_two", None: "unresolved"}[point]] += 1
    return {
        "parameter_power_hits_per_group": sorted(hits.values(), reverse=True),
        "refused_mismatch_witnesses": witnesses,
    }


def study(records, root, commitments):
    audit, fits, panels = inspect(records, commitments)
    config = settings()
    root = external(root)
    result = {"stage": "post hoc", "study_sha256": sha(audit), "terms": {}, "panels": {}}
    rules = {}
    for seed in config["followup"]["seeds"]:
        for name, rule in formulas(audit, fits, seed).items():
            if name == "linear":
                continue
            key = f"{name}-{seed}"
            rules[key] = (name, seed, rule)
            inputs = [x for _, batch in boxes() for x in batch]
            result["terms"][key] = {
                "all": delete_terms(rule, inputs),
                "offset_3": delete_terms(rule, (x for x in inputs if x[2] == 3)),
                "offset_314": delete_terms(rule, (x for x in inputs if x[2] == 314)),
            }

    for p, (summary, scores) in panels.items():
        logs = external(root / ("logs-" + p))
        manifest = read(records / p / "predictions.json")
        rows, _ = load_panel(root / p, p, read(commitments / f"panel_{p}.json"))
        direct, _ = cohorts(rows)
        report = review_decoders(direct, logs, manifest["files"], config)
        hits = report["parameter_power_hits_per_group"]
        if len(hits) != 25 or sum(hits) != sum(
            e["parameter"]["families"]["power"]["verified"] for e in scores["decoders"].values()
        ):
            raise ValueError("inconsistent derivative hit count")
        report["scores_sha256"] = summary["scores_sha256"]
        report["rounding"] = {}
        for key, (name, seed, rule) in rules.items():
            report["rounding"][key] = {}
            for mode in ("copied", "supplied"):
                file = logs / f"{mode}-{seed}.json.gz"
                if file_sha(file) != manifest["files"][file.name]:
                    raise ValueError("changed numeric predictions")
                report["rounding"][key][mode] = rounding(rule, unpack(file), name)
        result["panels"][p] = report
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=Path, default=ROOT)
    parser.add_argument("--commitments", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    output = study(args.records, args.external, args.commitments)
    write(args.output, output)
    print("Exploratory review", sha(output))
