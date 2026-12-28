"""Grade the occurrence experiment. Preserve inactive operations and all failures."""

from itertools import combinations

from .calculus import STOP, operators, request
from .reach_score import controls, paired, predict, snapshots

__all__ = ["contrasts", "controls", "diagnostics", "observe", "predict", "snapshots"]

PRIMARY = {
    ("indexed", "global"): {"contrasting"},
    ("ordered", "indexed"): {"contrasting"},
    ("context", "ordered"): {"pair_joint", "pair_verified"},
    ("pointer", "ordered"): {"pair_joint", "pair_verified"},
    ("weighted", "upward"): {"inactive_recall", "pair_joint"},
}


def decisions(pair, answers, responses):
    """Pool eligible counts across partners before averaging over the three views."""
    correct = eligible = stop = inactive = retained = active = 0
    for view, label, output in zip(pair, answers, responses, strict=True):
        nodes = list(operators(request(**view).expression))
        proposed, target = output["program"], label["program"]
        for _, pred, true in zip(nodes, proposed, target, strict=True):
            if true[1] == STOP:
                inactive += 1
                stop += pred[1] == STOP
            else:
                active += 1
                retained += pred[1] != STOP
        for a, b in combinations(range(len(nodes)), 2):
            if nodes[a][3].op == nodes[b][3].op and target[a][:2] != target[b][:2]:
                eligible += 1
                correct += all(proposed[i][:2] == target[i][:2] for i in (a, b))
    if not (eligible and inactive and active):
        raise ValueError("missing required repeated-operator intervention")
    return {
        "contrasting": correct / eligible,
        "inactive_recall": stop / inactive,
        "active_retention": retained / active,
        "contrasts_per_view": eligible,
        "inactive_per_view": inactive,
        "active_per_view": active,
    }


def observe(plan, name, snapshot, data, labels, outputs, dev):
    if len(outputs) != 2 * len(data):
        raise ValueError("prediction count")
    for j, (pair, ref) in enumerate(zip(data, labels, strict=True)):
        ab = outputs[2 * j : 2 * j + 2]
        metrics = paired(pair, ref["answers"], ab) | decisions(pair, ref["answers"], ab)
        yield {
            "panel": "repeat",
            "arm": name,
            "group": ref["group"],
            "stratum": ref["stratum"],
            "view": ref["view"],
            "metrics": metrics,
        }


def diagnostics(rows, output):
    return {
        "disagreements": round(2 * sum(r["metrics"]["disagreement"] for r in rows)),
        "pooled_contrasts_solved": sum(
            r["arm"] == "global" and r["metrics"]["contrasting"] > 0 for r in rows
        ),
        "exact_control_plan_misses": sum(
            r["arm"] == "exact" and not r["metrics"]["pair_joint"] for r in rows
        ),
    }


def contrasts(plan, stage):
    pairs = [*PRIMARY, ("context", "pointer"), ("upward", "pointer"), ("exact", "upward")]
    for a, b in pairs:
        for endpoint in (
            "contrasting",
            "inactive_recall",
            "active_retention",
            "pair_joint",
            "pair_verified",
            "pair_root",
            "pair_binding",
            "pair_rule",
            "address",
        ):
            main = endpoint in PRIMARY.get((a, b), ())
            yield "repeat", a, b, endpoint, True, "primary" if main else "diagnostic"
