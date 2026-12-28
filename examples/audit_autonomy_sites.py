"""Audit every new A–B pair using AST operations and dual-number values. No model imports."""

import argparse
import ast
import json
from collections import Counter
from itertools import product
from pathlib import Path

from . import audit_autonomy_groups as a
from .repeat_composition import digest, read, require


def exclusions(work):
    used, layouts, shapes, _ = a.prior_math()
    a.calculus(work, used, layouts, shapes)
    a.proofs(work, used, shapes, layouts)
    a.reach(work, used, layouts, shapes)
    a.routes(work, used, layouts, shapes)
    for stage in ("pilot", "confirm"):
        for pair in a.locked(work, "height", stage, "test"):
            for item in pair:
                text = item["text"]
                layouts.add(a.mask(text))
                shapes.add(a.structure(a._unwrapped(text)))
                used.update(x for x in a.fingerprint(text) if x is not None)
    return used, layouts, shapes


def check_trees(trees, stratum, view):
    edits = a.swapped(*trees)
    require(len(edits) == 2 and edits[0][1:] == edits[1][:0:-1], "inventory")
    require(1 <= min(e[0] for e in edits) <= max(e[0] for e in edits) <= 6, "radius")
    if view == 0:
        names = {ast.Add: "+", ast.Mult: "*", ast.Sub: "-"}
        for tree in trees:
            h = tree.left
            g = tree.right.right.left
            require(
                isinstance(tree.right.op, ast.Mult)
                and isinstance(tree.right.left, ast.Name)
                and isinstance(tree.right.right.op, ast.Pow)
                and tree.right.right.right.value in (2, 3),
                "withheld composition",
            )
            require(
                type(h.op) is type(g.op)
                and names[type(tree.op)] + names[type(h.op)] == stratum,
                "stratum",
            )


def audit(work):
    used, layouts, shapes = exclusions(work)
    index = read(a.PUBLIC / "sites/design/index.json")
    plan = read(Path("configs/autonomy_sites.json"))
    require(digest(plan) == index["config_sha256"], "configuration drift")
    result = {}
    for stage, count in (("smoke", 1), ("pilot", 2), ("confirm", 6)):
        data = a.locked(work, "sites", stage, "development")
        require(data == a.locked(work, "reach", stage, "development"), "strict development")
        banks = a.locked(work, "sites", stage, "banks")
        cfg = plan["stages"][stage]
        require(sorted(map(int, banks)) == cfg["seeds"], "training seeds")
        for bank in banks.values():
            rows = bank["mixed"]
            epochs = 2 if stage == "smoke" else 10
            require(len(rows) == epochs * cfg["train"] // 16, "updates")
            require(all(len(batch) == 16 for batch in rows), "batch size")
            for epoch in range(epochs):
                width = cfg["train"] // 16
                ids = [i for batch in rows[epoch * width : (epoch + 1) * width] for i in batch]
                require(sorted(ids) == list(range(cfg["train"])), "unbalanced epoch")
        inputs = a.locked(work, "sites", stage, "test")
        labels = a.locked(work, "sites", stage, "reference")
        pairs, seen, masks = {}, {}, {}
        for pair, label in zip(inputs, labels, strict=True):
            group, view = label["group"], label["view"]
            block = pairs.setdefault(group, {})
            require(view not in block, "duplicate view")
            block[view] = label["stratum"]
            require({row["partner"] for row in label["answers"]} == {0, 1}, "partners")
            trees = []
            for item, y in zip(pair, label["answers"], strict=True):
                require(set(item) == {"text", "domain"} and item["domain"] == "real", "roles")
                text = item["text"]
                source, target, numerator = a.fingerprint(text)
                require(numerator is None and target == a.values(y["target"]), "dual reference")
                require(a.fingerprint(y["answer"])[0] == target, "rendered reference")
                tree = a._unwrapped(text)
                trees.append(tree)
                code = list(a.plan_labels(tree))
                require(a.motif(tree) and 7 <= len(code) <= 9, "structure")
                require(code == y["program"] and code[0][0] == y["partner"], "program")
                signature = (source, target, a.structure(tree))
                key = group, y["partner"]
                if key not in seen:
                    require(source != target and used.isdisjoint((source, target)), "collision")
                    require(signature[2] not in shapes, "tree shape")
                    used.update((source, target))
                    shapes.add(signature[2])
                    seen[key] = signature
                require(seen[key] == signature, "view mismatch")
                mask = a.mask(text)
                require(
                    mask not in layouts and masks.setdefault(mask, group) == group, "layout"
                )
            check_trees(trees, label["stratum"], view)
        require(
            all(set(v) == {0, 1, 2} and len(set(v.values())) == 1 for v in pairs.values()),
            "views",
        )
        strata = Counter(v[0] for v in pairs.values())
        require(strata == {x + y: count for x, y in product("+-*", repeat=2)}, "strata")
        layouts.update(masks)
        result[stage] = {
            "expressions": 2 * len(inputs),
            "pairs": len(pairs),
            "sources": len(seen),
            "targets": len(seen),
            "shapes": len(seen),
            "layouts": len(masks),
            "strata": dict(strata),
            "points": len(a.GRID),
            "banks": len(banks),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(audit(args.work), sort_keys=True, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as h:
            h.write(result + "\n")
    print(result)
