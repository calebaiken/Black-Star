"""Recount the three primary contrasts from original logs with the standard library.

The decoder sensitivity check uses literal answers only. This intentionally
cannot certify alternative equivalent expressions. The main grader handles
those separately. There are no imports from the training or scoring package.
"""

import argparse
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path
from statistics import mean

from .academy_followup_holdouts import external
from .check_academy_followup import files
from .check_artifacts import compare


def nearest_even(number):
    """Integer long division, including the exact binary half-unit case."""
    numerator, denominator = number.as_integer_ratio()
    floor, rest = divmod(numerator, denominator)
    return floor + int(rest * 2 > denominator or (rest * 2 == denominator and floor % 2))


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def key(prompt):
    payload = json.dumps(["academy-ii-1", prompt], separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()[:24]


def reference(path):
    params, central = {}, {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        text = row["prompt"]
        if row["split"] == "parameter":
            kind = (
                "power"
                if text.startswith("diff ")
                else "linear"
                if text.startswith("solve ")
                else "add"
            )
            params[key(text)] = kind, row["answer"]
        elif row["split"] == "factorial":
            matched = re.fullmatch(r"diff ([0-9]{3})\*x\*\*([789])\+3", text)
            if matched:
                a, n = map(int, matched.groups())
                if row["answer"] != f"{sum(a for _ in range(n))}*x**{n - 1}":
                    raise ValueError("derivative label changed")
                central[key(text)] = (a, n, 3)
    if Counter(k for k, _ in params.values()) != {"add": 46, "linear": 96, "power": 25}:
        raise ValueError("parameter denominator changed")
    if len(set(central.values())) != 48 or len(central) != 48:
        raise ValueError("central denominator changed")
    return params, central


def predictions(path):
    rows = [json.loads(line) for line in path.read_bytes().splitlines()]
    index = {p["id"]: p for p in rows}
    if len(index) != len(rows):
        raise ValueError("duplicate prediction")
    return index


def recount(params, central, logs, seed, data):
    counts, rates = {}, {}
    totals = Counter(k for k, _ in params.values())
    for order in ("strict", "shuffle"):
        name = f"small_{order}_flat-{seed}"
        raw = predictions(logs / (name + ".jsonl"))
        hits = Counter({k: 0 for k in totals})
        for i, (k, label) in params.items():
            hits[k] += raw[i].get("text") == label
        recorded = data["decoders"][name]["parameter"]["families"]
        if any(hits[k] != recorded[k]["exact"] for k in hits):
            raise ValueError("literal decoder count disagrees")
        counts[order] = dict(hits)
        rates[order] = mean(Fraction(hits[k], v) for k, v in totals.items())
    for name in ("digits", "varied"):
        raw = predictions(logs / f"reader_{name}-{seed}.jsonl")
        hits = sum(
            raw[i]["fields"]
            == {"coefficient": str(a), "degree": str(n), "offset": "3", "variable": "x"}
            for i, (a, n, _) in central.items()
        )
        if hits != data["readers"][f"{name}-{seed}"]["cells"]["central_base"]["correct_fields"]:
            raise ValueError("operand count disagrees")
        counts[name] = hits
        rates[name] = Fraction(hits, len(central))
    table = read(logs / f"supplied-{seed}.json.gz")
    values = {tuple(t["input"]): t for t in table}
    if len(values) != len(table):
        raise ValueError("ambiguous operand response")
    for name in ("crossed", "original"):
        hits = sum(nearest_even(values[k][name][1]) == k[1] - 1 for k in central.values())
        if hits != data["arithmetic"][f"{name}-{seed}"]["central_base"]["decrement"]["correct"]:
            raise ValueError("rounded arithmetic count disagrees")
        counts[name] = hits
        rates[name] = Fraction(hits, len(central))
    return {
        "counts": counts,
        "paired_differences": {
            "order": float(rates["strict"] - rates["shuffle"]),
            "extraction": float(rates["digits"] - rates["varied"]),
            "arithmetic": float(rates["crossed"] - rates["original"]),
        },
    }


def audit(root, records):
    root = external(root)
    checked = compare(root, files(records, private=True))
    if checked["errors"]:
        raise ValueError("external bytes differ from the archived predictions")
    result = {"external": checked, "order_metric": "literal equal-family mean", "panels": {}}
    for p in ("A", "B"):
        params, central = reference(root / p / "panel.jsonl")
        summary = read(records / p / "summary.json")
        data = read(records / p / "scores.json.gz")
        runs = {
            str(s): recount(params, central, root / f"logs-{p}", s, data)
            for s in (7, 8, 9, 10, 11)
        }
        agrees = {}
        for k in ("order", "extraction", "arithmetic"):
            primary = summary["primary"][k]
            effects = [v["paired_differences"][k] for v in runs.values()]
            agrees[k] = all(
                math.isclose(x, y, rel_tol=0, abs_tol=1e-12)
                for x, y in zip(effects, primary["values"], strict=True)
            )
            if k != "order" and not agrees[k]:
                raise ValueError("reported contrast disagrees with raw counts")
        result["panels"][p] = {
            "scores_sha256": summary["scores_sha256"],
            "same_paired_effects": agrees,
            "by_seed": runs,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("external", type=Path)
    p.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = audit(args.external, args.records)
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(report, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")
    print(report["external"])
    for name, item in report["panels"].items():
        print(name, item["same_paired_effects"])
