"""Quantitative analysis helpers for the compositional reasoning experiments."""

from __future__ import annotations

import math
import random
import statistics
import time
from collections import Counter

import numpy as np

from ..mir import Store, equivalence, parse
from ..mir.corpus import CASES
from ..mir.equiv import key_equivalence, sympy_naive_equivalence


def split_key(task) -> str:
    split = task.split
    split = split.removeprefix("pilot-")
    return split


def _f(value: float, nd: int = 4) -> float:
    return round(float(value), nd)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    solved = [r for r in rows if r.get("solved")]
    return {
        "n": n,
        "solved": len(solved),
        "solved_rate": _f(len(solved) / max(1, n)),
        "conditional_only": sum(1 for r in rows if r.get("conditional_only")),
        "mean_states": _f(statistics.mean([r["states_expanded"] for r in rows]) if n else 0, 3),
        "mean_verifications": _f(
            statistics.mean([r["verifications"] for r in rows]) if n else 0, 3
        ),
        "median_verifications": _f(
            statistics.median([r["verifications"] for r in rows]) if n else 0, 3
        ),
        "mean_prim_steps": _f(
            statistics.mean([r["prim_steps"] for r in solved]) if solved else 0, 3
        ),
        "mean_depth": _f(statistics.mean([r["depth"] for r in solved]) if solved else 0, 3),
        "mean_elapsed_s": _f(statistics.mean([r["elapsed_s"] for r in rows]) if n else 0, 5),
        "total_elapsed_s": _f(sum(r["elapsed_s"] for r in rows), 3),
        "mean_macro_applications": _f(
            statistics.mean([r["macro_applications"] for r in solved]) if solved else 0, 3
        ),
        "plans_tried": sum(int(r.get("plans_tried", 0)) for r in rows),
        "plan_steps": sum(int(r.get("plan_steps", 0)) for r in rows),
        "solved_by_plan": sum(1 for r in rows if r.get("solved_by_plan")),
        "reasons": dict(sorted(Counter(r["reason"] for r in rows).items())),
    }


def _percentile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    index = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[index]


def paired_stats(
    rows_a: list[dict],
    rows_b: list[dict],
    metric: str = "solved",
    *,
    seed: int = 0,
    n_boot: int = 2000,
) -> dict:
    """Paired bootstrap comparison A - B over identical task ids."""
    a = {r["task_id"]: r for r in rows_a}
    b = {r["task_id"]: r for r in rows_b}
    ids = sorted(set(a) & set(b))
    if metric == "solved":
        values = [int(bool(a[i]["solved"])) - int(bool(b[i]["solved"])) for i in ids]
        a_only = sum(1 for i in ids if a[i]["solved"] and not b[i]["solved"])
        b_only = sum(1 for i in ids if b[i]["solved"] and not a[i]["solved"])
    elif metric == "conditional_only":
        values = [
            int(bool(a[i]["conditional_only"])) - int(bool(b[i]["conditional_only"]))
            for i in ids
        ]
        a_only = sum(
            1 for i in ids if a[i]["conditional_only"] and not b[i]["conditional_only"]
        )
        b_only = sum(
            1 for i in ids if b[i]["conditional_only"] and not a[i]["conditional_only"]
        )
    else:
        values = [float(a[i][metric]) - float(b[i][metric]) for i in ids]
        a_only = sum(1 for x in values if x > 0)
        b_only = sum(1 for x in values if x < 0)
    n = len(values)
    if n == 0:
        return {"metric": metric, "n": 0, "diff": 0.0, "ci95": [0.0, 0.0]}
    diff = statistics.mean(values)
    rng = random.Random(seed)
    means = []
    for _ in range(n_boot):
        means.append(sum(values[rng.randrange(n)] for _ in range(n)) / n)
    means.sort()
    return {
        "metric": metric,
        "n": n,
        "diff": _f(diff, 5),
        "ci95": [_f(_percentile(means, 0.025), 5), _f(_percentile(means, 0.975), 5)],
        "a_only": a_only,
        "b_only": b_only,
    }


def condition_summary(rows: list[dict]) -> dict:
    return summarize(rows)


# ---------------------------------------------------------------------------
# MIR vs baseline representations on the frozen 69-case domain corpus


def mir_benchmark() -> dict:
    from .. import sentinel_v3

    t0 = time.perf_counter()
    mir_rows = []
    key_rows = []
    naive_rows = []
    for case in CASES:
        store = Store()
        lhs = parse(store, case.lhs)
        rhs = parse(store, case.rhs)
        report = equivalence(store, lhs, rhs, case.assumptions)
        mir_rows.append(
            {
                "id": case.id,
                "category": case.category,
                "expected": case.expected,
                "got": report.status,
                "match": report.status == case.expected,
                "method": report.method,
                "seconds": None,
            }
        )
        key_status = "valid" if key_equivalence(store, lhs, rhs) else "unknown"
        key_rows.append(
            {
                "id": case.id,
                "expected": case.expected,
                "got": key_status,
                "sound_valid": not (key_status == "valid" and case.expected != "valid"),
            }
        )
        naive_rows.append(
            {
                "id": case.id,
                "expected": case.expected,
                "claimed_valid": sympy_naive_equivalence(store, lhs, rhs),
            }
        )
    mir_seconds = time.perf_counter() - t0

    t0 = time.perf_counter()
    sentinel_rows = []
    for case in CASES:
        store = Store()
        lhs = parse(store, case.lhs)
        rhs = parse(store, case.rhs)
        variables = sorted(store.variables(lhs) | store.variables(rhs))
        A = case.assumptions
        context = {
            "symbols": {name: "1" for name in variables},
            "domain": "real",
            "positive": sorted(A.positive),
            "negative": sorted(A.negative),
            "nonnegative": sorted(A.nonnegative),
            "nonpositive": sorted(A.nonpositive),
            "nonzero": sorted(set(A.nonzero) | set(A.excluded)),
            "integers": sorted(A.integer),
        }
        report = sentinel_v3.check(
            {
                "check": "identity",
                "candidate": case.lhs,
                "reference": case.rhs,
                "context": context,
            }
        )
        outcome = getattr(report.outcome, "value", str(report.outcome))
        mapping = {
            "VERIFIED": "valid",
            "ASSUMPTION_DEPENDENT": "conditional",
            "CONTRADICTED": "refuted",
            "DOMAIN_VIOLATION": "refuted",
        }
        mapped = mapping.get(outcome, "undecided")
        sentinel_rows.append(
            {
                "id": case.id,
                "expected": case.expected,
                "outcome": outcome,
                "mapped": mapped,
                "match": mapped == case.expected,
                "decided": mapped != "undecided",
                "sound": mapped == "undecided" or mapped == case.expected,
            }
        )
    sentinel_seconds = time.perf_counter() - t0

    # Naive SymPy timing was included in mir_seconds (recomputed inside loop),
    # so time it separately for an apples-to-apples baseline number.
    t0 = time.perf_counter()
    for case in CASES:
        store = Store()
        lhs = parse(store, case.lhs)
        rhs = parse(store, case.rhs)
        sympy_naive_equivalence(store, lhs, rhs)
    naive_seconds = time.perf_counter() - t0

    # Representation coverage: can the AXIOM polynomial Expr represent both
    # sides of each corpus case?
    from ..composition.expressions import Invalid, Unsupported
    from ..composition.expressions import parse as axiom_parse

    axiom_supported = 0
    for case in CASES:
        try:
            axiom_parse(case.lhs)
            axiom_parse(case.rhs)
            axiom_supported += 1
        except (Invalid, Unsupported, ValueError, TypeError):
            continue

    expected_counts = Counter(c.expected for c in CASES)
    mir_matches = sum(1 for r in mir_rows if r["match"])
    naive_valid = [r for r in naive_rows if r["claimed_valid"]]
    naive_unsound = [r for r in naive_valid if r["expected"] != "valid"]
    sentinel_decided = [r for r in sentinel_rows if r["decided"]]
    sentinel_correct = [r for r in sentinel_decided if r["match"]]
    return {
        "n_cases": len(CASES),
        "expected_counts": dict(sorted(expected_counts.items())),
        "mir": {
            "matches": mir_matches,
            "status_counts": dict(sorted(Counter(r["got"] for r in mir_rows).items())),
            "seconds": _f(mir_seconds, 3),
            "mismatches": [r for r in mir_rows if not r["match"]],
        },
        "sentinel_v3_projection": {
            "decided": len(sentinel_decided),
            "correct_decided": len(sentinel_correct),
            "undecided": len(sentinel_rows) - len(sentinel_decided),
            "unsound_decided": sum(1 for r in sentinel_decided if not r["match"]),
            "seconds": _f(sentinel_seconds, 3),
            "outcomes": dict(sorted(Counter(r["outcome"] for r in sentinel_rows).items())),
        },
        "naive_sympy_simplify": {
            "claimed_valid": len(naive_valid),
            "unsound_valid_on_conditional_or_refuted": len(naive_unsound),
            "unsound_rate_among_valid_claims": _f(
                len(naive_unsound) / max(1, len(naive_valid)), 4
            ),
            "recall_valid": _f(
                sum(1 for r in naive_rows if r["expected"] == "valid" and r["claimed_valid"])
                / max(1, expected_counts["valid"]),
                4,
            ),
            "refuted_detected": sum(
                1 for r in naive_rows if r["expected"] == "refuted" and not r["claimed_valid"]
            ),
            "seconds": _f(naive_seconds, 3),
        },
        "axiom_structural_key": {
            "nontrivial_valid": sum(1 for r in key_rows if r["got"] == "valid"),
            "valid_expected": expected_counts["valid"],
        },
        "axiom_expression_coverage": {
            "cases_both_sides_parse": axiom_supported,
            "of": len(CASES),
            "mir_cases_parsed": len(CASES),
        },
        "dag_structure_example": _dag_example(),
    }


def _dag_example() -> dict:
    """Logical tree size vs unique shared nodes for iterated reuse."""
    from ..composition.expressions import Expr, Op, Unsupported

    rows = []
    for depth in range(1, 7):
        store = Store()
        node = store.var("x")
        expr = Expr.variable("x")
        axiom_failed = False
        for _ in range(depth):
            node = store.add(store.mul(node, node), node)
            if not axiom_failed:
                try:
                    expr = Expr.combine(Op.ADD, Expr.combine(Op.MUL, expr, expr), expr)
                except Unsupported:
                    axiom_failed = True
        unique = len({sub for _, sub in store.walk(node)})
        logical = store.get(node).size
        row = {
            "steps": depth,
            "mir_unique_nodes": unique,
            "mir_logical_size": logical,
            "mir_compression_ratio": _f(logical / max(1, unique), 2),
            "axiom_supported": not axiom_failed,
        }
        if not axiom_failed:
            row["axiom_logical_tree_size"] = expr.size
            row["axiom_size_over_mir_unique_nodes"] = _f(expr.size / max(1, unique), 2)
        rows.append(row)
    return {
        "note": "MIR logical tree size counts repeated occurrences (Node.size = 1 + sum child sizes); unique nodes count hash-consed store entries. MIR's n-ary add/mul flatten nested same-op nodes, so MIR and AXIOM (binary trees) logical sizes differ slightly. AXIOM refuses expressions beyond its configured tree budget.",
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# adaptive ladder and learned STOP gate


def ladder_analysis(rows_by_mode_budget: dict) -> dict:
    """Reliability curve and verification-guided adaptive simulation."""
    out: dict = {}
    for mode, by_budget in rows_by_mode_budget.items():
        budgets = sorted(by_budget, key=lambda x: x[0])
        curve = []
        for states, ver in budgets:
            rows = by_budget[(states, ver)]
            s = summarize(rows)
            curve.append(
                {
                    "max_states": states,
                    "max_verifications": ver,
                    "n": s["n"],
                    "solved": s["solved"],
                    "coverage": s["solved_rate"],
                    "accuracy_among_accepted": 1.0 if s["solved"] else None,
                    "abstain_rate": _f(1.0 - s["solved_rate"]),
                    "mean_verifications_all": s["mean_verifications"],
                    "mean_verifications_accepted": _f(
                        statistics.mean([r["verifications"] for r in rows if r["solved"]])
                        if s["solved"]
                        else 0,
                        3,
                    ),
                    "reasons": s["reasons"],
                }
            )
        by_task_budget = {
            (states, ver): {r["task_id"]: r for r in rows}
            for (states, ver), rows in by_budget.items()
        }
        if by_task_budget:
            ids = sorted(next(iter(by_task_budget.values())).keys())
            cumulative_ver = 0.0
            cumulative_states = 0.0
            solved = 0
            for task_id in ids:
                ver_sum = 0.0
                state_sum = 0.0
                for budget in budgets:
                    row = by_task_budget[budget][task_id]
                    ver_sum += row["verifications"]
                    state_sum += row["states_expanded"]
                    if row["solved"]:
                        solved += 1
                        break
                cumulative_ver += ver_sum
                cumulative_states += state_sum
            out[str(mode)] = {
                "reliability_curve": curve,
                "adaptive_verification_guided": {
                    "n": len(ids),
                    "solved": solved,
                    "coverage": _f(solved / max(1, len(ids))),
                    "abstain": len(ids) - solved,
                    "accuracy_among_accepted": 1.0 if solved else None,
                    "mean_cumulative_verifications": _f(cumulative_ver / max(1, len(ids)), 3),
                    "mean_cumulative_states": _f(cumulative_states / max(1, len(ids)), 3),
                },
            }
    return out


def stop_features(
    signature: tuple[float, ...],
    root_op: str,
    nvars: int,
    row: dict,
    mode: bool,
    max_states: int,
    max_ver: int,
) -> list[float]:
    reasons = [
        "state_budget",
        "verification_budget",
        "depth_budget",
        "frontier_exhausted",
        "solved",
    ]
    root_order = [
        "add",
        "mul",
        "neg",
        "div",
        "pow",
        "sqrt",
        "log",
        "exp",
        "sin",
        "cos",
        "var",
        "num",
    ]
    feats = list(signature)
    feats.append(1.0 if root_op in root_order else 0.0)
    feats += [1.0 if root_op == op else 0.0 for op in root_order]
    feats += [
        min(1.0, nvars / 8.0),
        1.0 if row["solved"] else 0.0,
        min(1.0, row["verifications"] / max(1, max_ver)),
        min(1.0, row["states_expanded"] / max(1, max_states)),
    ]
    feats += [1.0 if row["reason"] == reason else 0.0 for reason in reasons]
    feats.append(1.0 if mode else 0.0)
    return feats


def fit_logistic(
    x: list[list[float]], y: list[int], *, steps: int = 500, lr: float = 0.5, l2: float = 0.01
) -> list[float]:
    X = np.asarray(x, dtype=np.float64)
    X = np.concatenate([X, np.ones((X.shape[0], 1))], axis=1)
    target = np.asarray(y, dtype=np.float64)
    w = np.zeros(X.shape[1], dtype=np.float64)
    for _ in range(steps):
        z = np.clip(X @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - target) / max(1, X.shape[0]) + l2 * w
        grad[-1] -= l2 * w[-1]
        w -= lr * grad
    return [float(v) for v in w]


def predict_logistic(w: list[float], x: list[float]) -> float:
    z = sum(a * b for a, b in zip(w[:-1], x)) + w[-1]
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


__all__ = [
    "condition_summary",
    "fit_logistic",
    "ladder_analysis",
    "mir_benchmark",
    "paired_stats",
    "predict_logistic",
    "split_key",
    "stop_features",
    "summarize",
]
