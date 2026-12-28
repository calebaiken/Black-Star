"""Audit the unseen tree experiment independently from models, executor and case generator."""

import argparse
import ast
import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import audit_autonomy_groups as a
from .repeat_composition import digest, read, require


def audit(work):
    used, layouts, shapes, _ = a.prior_math()
    a.calculus(work, used, layouts, shapes)
    a.proofs(work, used, shapes, layouts)
    a.reach(work, used, layouts, shapes)
    a.routes(work, used, layouts, shapes)
    public = a.PUBLIC / "height"
    plan = read(Path("configs/autonomy_height.json"))
    index = read(public / "design/index.json")
    require(digest(plan) == index["config_sha256"], "config")
    audit = {}
    for stage, n in (("pilot", 2), ("confirm", 5)):
        x = a.locked(work, "height", stage, "test")
        labels = a.locked(work, "height", stage, "reference")
        distinct, blocks, pairs = {}, {}, {}
        strata = Counter()
        for pair, ref in zip(x, labels, strict=True):
            require(len(pair) == 2, "partner count")
            trees = []
            group = ref["group"]
            domain = ref["domain"]
            require({r["partner"] for r in ref["answers"]} == {0, 1}, "partner roles")
            for view, target in zip(pair, ref["answers"], strict=True):
                require(
                    set(view) == {"text", "domain"} and view["domain"] == domain, "nonblind"
                )
                text = view["text"]
                p, d, numerator = a.fingerprint(text)
                require((numerator is None) == (domain == "real"), "domain")
                require(d == a.values(target["target"]), "independent reference")
                tree = a._unwrapped(text)
                trees.append(tree)
                require(a.motif(tree), "product chain")
                op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(tree.op)]
                require(op == ref["root"], "operator")
                program = list(a.plan_labels(tree))
                require(
                    program == target["program"] and program[0][0] == target["partner"], "plan"
                )
                key = (group, target["partner"])
                signature = (p, d, numerator, a.structure(tree))
                if key not in distinct:
                    entries = {p, d} if numerator is None else {p, d, numerator}
                    require(
                        len(entries) == 2 + int(numerator is not None)
                        and used.isdisjoint(entries),
                        "canonical leak",
                    )
                    require(signature[-1] not in shapes, "masked tree leak")
                    distinct[key] = signature
                    shapes.add(signature[-1])
                    used.update(entries)
                require(distinct[key] == signature, "sibling mismatch")
                mask = a.mask(text)
                require(
                    mask not in layouts and blocks.setdefault(mask, group) == group,
                    "masked layout leak",
                )
            edits = a.swapped(*trees)
            require(len(edits) == 2 and edits[0][1:] == edits[1][:0:-1], "leaf inventory")
            require([v[0] for v in edits] == [ref["depth"]] * 2, "distance")
            stratum = f"{ref['depth']}/{ref['root']}/{domain}"
            views = pairs.setdefault(group, {})
            require(ref["view"] not in views, "duplicate view")
            views[ref["view"]] = stratum
        for group, views in pairs.items():
            require(set(views) == {0, 1, 2} and len(set(views.values())) == 1, "view set")
            strata[views[0]] += 1
        expect = {
            f"{h}/{op}/{d}": n for h, op, d in product([11, 12, 13], "+-*", ["real", "nonzero"])
        }
        require(strata == expect, "stratum balance")
        layouts.update(blocks)
        audit[stage] = {
            "strata": dict(strata),
            "groups": len(pairs),
            "expressions": len(x) * 2,
            "layouts": len(blocks),
            "anchors": len(distinct),
            "points": len(a.GRID),
        }
    return audit


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = json.dumps(audit(args.work), sort_keys=True, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as target:
            target.write(result + "\n")
    print(result)
