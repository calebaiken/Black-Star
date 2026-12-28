"""Evaluate correlated swaps as one problem. No pair membership reaches a network."""

from collections import Counter

from .calculus import MINUS, PLUS, TIMES, propose
from .programs_score import adjudicate, answer


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return ["exact"]


def predict(plan, name, model, data, development):
    flat = [v for pair in data for v in pair]
    return answer(plan, name, model, flat)


def constrain(program):
    """Explicit inference control. Uses only previously predicted bits, never teacher tags."""
    return [
        [left * right if rule in (PLUS, MINUS, TIMES) else select, rule, left, right]
        for select, rule, left, right in program
    ]


def paired(views, refs, outputs):
    measures = Counter()
    roots = []
    for view, ref, out in zip(views, refs, outputs, strict=True):
        m, _ = adjudicate(view, ref, out)
        root = out["program"][0][0]
        target = ref["program"][0][0]
        if target != ref["partner"]:
            raise ValueError("bad swap")
        roots.append(root)
        measures.update({k: v / 2 for k, v in m.items()})
        measures["root"] += int(root == target) / 2
        measures["root_insertion"] += int(root > target)
        measures["root_omission"] += int(root < target)
    return {
        **measures,
        "root_flip": roots[0] != roots[1],
        **{
            "pair_" + k: measures[k] == 1
            for k in ("joint", "verified", "root", "binding", "rule")
        },
    }


def observe(plan, name, snapshot, data, labels, outputs, dev):
    if len(outputs) != 2 * len(data):
        raise ValueError("wrong prediction count")
    for j, (pair, ref) in enumerate(zip(data, labels, strict=True)):
        values = outputs[2 * j : 2 * j + 2]
        arms = {name: values}
        if name != "exact":
            arms[name + "_consistent"] = [
                propose(**v, program=constrain(o["program"]))
                for v, o in zip(pair, values, strict=True)
            ]
        for key, responses in arms.items():
            stats = paired(pair, ref["answers"], responses)
            if (
                ref["panel"] == "distant"
                and key in ("pointer6", "upward6")
                and (stats["root_flip"] or stats["root"] != 0.5)
            ):
                raise ValueError("information outside architectural radius")
            yield {
                "arm": key,
                "panel": ref["panel"],
                "group": ref["group"],
                "view": ref["view"],
                "metrics": stats,
            }


def diagnostics(rows, output):
    return {
        "disagreements": round(2 * sum(r["metrics"]["disagreement"] for r in rows)),
        "structural_control_misses": sum(
            r["arm"] == "exact" and not r["metrics"]["pair_joint"] for r in rows
        ),
    }


def contrasts(plan, stage):
    models = list(plan["rounds"])
    main = [
        ("upward6", "pointer6"),
        ("pointer10", "pointer6"),
        ("upward10", "upward6"),
        ("upward10", "pointer10"),
    ]
    for panel in plan["panels"]:
        for a, b in (
            main + [(k + "_consistent", k) for k in models] + [("exact", k) for k in models]
        ):
            for metric in (
                "pair_root",
                "pair_verified",
                "pair_joint",
                "verified",
                "pair_binding",
            ):
                primary = (
                    metric in ("pair_root", "pair_verified")
                    and (a, b) in main
                    and panel == ("shallow" if a == "upward6" else "distant")
                )
                yield panel, a, b, metric, True, "primary" if primary else "diagnostic"
