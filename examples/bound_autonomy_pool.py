"""Post-fit expressivity bounds for the *specific* pooled, kind-conditioned plan head."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

from blackstar.autonomy.calculus import RULES, execute, operators, request
from blackstar.autonomy.design import Study
from blackstar.composition.expressions import Op
from blackstar.geometry.records import publish, read, require_hash

from .repeat_composition import require

FIELDS = ("address", "rule", "binding", "joint", "equivalent")


def collisions(nodes, plan):
    """Same kind must emit a single expansion, rule and incoming-edge bit respectively."""
    addresses, rules, incoming = (defaultdict(set) for _ in range(3))
    for node, (expand, rule, left, right) in zip(nodes, plan, strict=True):
        addresses[node.op].add(expand)
        rules[node.op].add(rule)
        incoming[node.children[0].op].add(left)
        incoming[node.children[1].op].add(right)
    return {
        name: sorted(k.value for k, vals in assignments.items() if len(vals) > 1)
        for name, assignments in (
            ("address", addresses),
            ("rule", rules),
            ("binding", incoming),
        )
    }


def possibilities(nodes):
    """Enumerate valid programs up to zero-output equivalence of a constant STOP.

    Any rule different from the node's kind must be STOP, with both edges
    and expansion off. Replacing each such rule by the correct typed rule
    leaves zero derivative. Non-power expansion is then determined by both
    child flags, which must give the same result at every site of that kind.
    A power can expand only with an active base and an inactive exponent.
    Thus at most 2^6 child tables times two power decisions are needed.
    """
    seen = sorted({c.op for n in nodes for c in n.children})
    has_power = any(n.op is Op.POWER for n in nodes)
    for bits in product((0, 1), repeat=len(seen)):
        flags = dict(zip(seen, bits, strict=True))
        for power in range(1 + int(has_power)):
            expansions = {}
            program = []
            for node in nodes:
                left, right = (flags[c.op] for c in node.children)
                if node.op is Op.POWER:
                    if right or power > left:
                        break
                    expansion = power
                else:
                    expansion = left * right
                if expansions.setdefault(node.op, expansion) != expansion:
                    break
                program.append([expansion, RULES[node.op], left, right])
            else:
                yield program


def ceiling(query, plan, target):
    """Relax the network to an independent arbitrary table per *individual input*."""
    nodes = [node for *_, node in operators(query.expression)]
    conflicts = collisions(nodes, plan)
    possible = {key: not errors for key, errors in conflicts.items()}
    possible["joint"] = all(possible.values())
    possible["equivalent"] = any(execute(query, p) == target for p in possibilities(nodes))
    require(not possible["joint"] or possible["equivalent"], "inconsistent target or bound")
    return possible, conflicts


def analyze(root, stage):
    study = Study("programs", root / "programs")
    queries, labels = study.data(stage, "test"), study.data(stage, "reference")
    review = study.archive / stage / "review"
    ledger = read(review / "inference.json.gz")
    predictions = {}
    for seed in study.configuration()["stages"][stage]["seeds"]:
        key = f"global-{seed}-last"
        path = study.root / stage / "predictions" / f"{key}.json.gz"
        outputs = read(path)["outputs"]
        require_hash(outputs, ledger[key]["outputs_sha256"], "pooled outputs")
        require(len(outputs["answers"]) == len(queries), "missing cases")
        predictions[seed] = outputs["answers"]
    stats = defaultdict(Counter)
    examples = {}
    for i, (case, ref) in enumerate(zip(queries, labels, strict=True)):
        q = request(**case)
        nodes = [node for *_, node in operators(q.expression)]
        target = {int(k): Fraction(v) for k, v in ref["target"]}
        ok, conflicts = ceiling(q, ref["program"], target)
        key = ref["panel"], ref["shape"]
        stats[key].update(views=1, **ok)
        if not ok["joint"]:
            examples.setdefault(
                (key[0], ok["equivalent"]), {"input": case, "conflicts": conflicts}
            )
        for responses in predictions.values():
            program = responses[i]["program"]
            require(not any(collisions(nodes, program).values()), "kind alias violated")
            if not ok["equivalent"] and responses[i]["answer"] is not None:
                require(execute(q, program) != target, "counterexample to bound")
    results = {}
    for panel in sorted({k[0] for k in stats}):
        rows = [v for (p, _), v in stats.items() if p == panel]
        require(len({v["views"] for v in rows}) == 1, "imbalance")
        n = rows[0]["views"]
        totals = sum(rows, Counter())
        results[panel] = {
            "groups": len(rows),
            "views_per_group": n,
            "possible_groups": {k: sum(v[k] == n for v in rows) for k in FIELDS},
            "possible_views": {k: totals[k] for k in FIELDS},
            "example_conflicts": [
                dict(data, equivalent_possible=e)
                for (p, e), data in sorted(examples.items())
                if p == panel
            ],
        }
    return {
        "actual_predictions_checked": len(queries) * len(predictions),
        "panels": results,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.output, {s: analyze(args.work, s) for s in ("pilot", "confirm")})
