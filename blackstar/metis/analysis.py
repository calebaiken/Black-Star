"""Block-paired inference, realized scientific endpoints and forecast diagnostics."""

import functools
import operator
from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.stats import rankdata

from .experiment import summary
from .state import ACTIONS


def calibration(p, y):
    p, y = np.asarray(p, dtype=float).ravel(), np.asarray(y, dtype=float).ravel()
    if (
        not len(p)
        or p.shape != y.shape
        or not ((0 <= p) & (p <= 1) & ((y == 0) | (y == 1))).all()
    ):
        raise ValueError("invalid calibration sample")
    q = p.clip(1e-7, 1 - 1e-7)
    bins = []
    indices = np.minimum(9, (p * 10).astype(int))
    for i in range(10):
        m = indices == i
        if m.any():
            bins.append([i, int(m.sum()), float(p[m].mean()), float(y[m].mean())])
    n = y.sum()
    auc = (
        None
        if n == 0 or n == len(y)
        else float((rankdata(p)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n)))
    )
    return {
        "brier": float(np.mean((p - y) ** 2)),
        "nll": float(-np.mean(y * np.log(q) + (1 - y) * np.log1p(-q))),
        "ece": float(sum(count * abs(f - r) for _, count, f, r in bins) / len(p)),
        "bins": bins,
        "auc": auc,
    }


def risk_curve(p, y):
    # Keep ties intact, including when every probability is equal.
    order = np.argsort(-p, kind="stable")
    hits = np.cumsum(y[order])
    ends = np.r_[np.diff(p[order]) != 0, True]
    n = np.arange(1, len(order) + 1)[ends]
    return np.column_stack([n / len(p), 1 - hits[ends] / n, p[order][ends]]).tolist()


def grouped(differences, groups):
    x = np.array(differences, dtype=float)
    g = np.asarray(groups)
    if x.ndim != 2 or x.shape[1] != len(g) or not np.isfinite(x).all() or not len(g):
        raise ValueError("expected [seed, case] and one group per case")
    return np.array([x[:, g == k].mean() for k in np.unique(g)])


def interval(x):
    rng = np.random.default_rng(82701)
    samples = rng.choice(x, (4000, len(x))).mean(1)
    return {
        "groups": len(x),
        "mean": float(x.mean()),
        "ci": np.quantile(samples, [0.025, 0.975]).tolist(),
    }


def sign_test(x):
    if len(x) <= 16:
        signs = np.array(list(product((-1, 1), repeat=len(x))))
        return float(np.mean(signs @ x >= x.sum() - 1e-12))
    rng = np.random.default_rng(82702)
    exceed = 0
    for _ in range(100):
        exceed += int(np.sum(rng.choice([-1, 1], (1000, len(x))) @ x >= x.sum() - 1e-12))
    return (exceed + 1) / 100001


def holm(p):
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    adjusted[order] = np.maximum.accumulate(
        np.minimum(1.0, np.array(p)[order] * np.arange(len(p), 0, -1))
    )
    return adjusted.tolist()


def matrix_y(domain, rows):
    return np.array(
        [[r["outcomes"][a]["success"] for a in ACTIONS[domain]] for r in rows], float
    )


def join(domain, rows, runs):
    """Align before scoring. A direct execution must reproduce its paired exhaustive grade."""
    result = defaultdict(list)
    for run in runs:
        combined = []
        for case, record in zip(rows, run["records"], strict=True):
            if record["key"] != case["key"]:
                raise ValueError("unpaired record")
            a = record["action"]
            if a is None:
                if run["arm"] != "selective" or "outcome" in record:
                    raise ValueError("unexpected abstention")
                grade = {
                    "success": False,
                    "calls": 0,
                    "expansions": 0,
                    "cpu": 0.0,
                    "reason": "abstain",
                    "rss": 0.0,
                }
            else:
                expected = case["outcomes"][a]
                grade = record.get("outcome", expected)
                for k in (
                    "success",
                    "calls",
                    "expansions",
                    "reason",
                    "verification",
                    "metrics",
                ):
                    if grade.get(k) != expected.get(k):
                        raise ValueError("deployed outcome differs from census")
            combined.append({**record, **grade})
        result[run["arm"]].append(combined)
    return result


def metrics(domain, dev, rows, runs):
    names = ACTIONS[domain]
    best = summary(domain, dev["development"])["fixed"]
    census = summary(domain, rows, best)
    y = matrix_y(domain, rows)
    base = matrix_y(domain, dev["train"]).mean(0)
    groups = [r["meta"]["group"] for r in rows]
    joined = join(domain, rows, runs)
    scores = {
        k: np.array([[float(r["success"]) for r in b] for b in batches])
        for k, batches in joined.items()
    }
    if not (scores["fixed"] == y[:, names.index(best)]).all():
        raise ValueError("fixed action changed")
    policies = {}
    for key, batches in joined.items():
        flat = functools.reduce(operator.iadd, batches, [])
        success = scores[key]
        n = len(flat)
        kept = [r for r in flat if r["action"] is not None]
        gain = grouped(success - scores["fixed"], groups)
        item = {
            "success": float(success.mean()),
            "by_seed": success.mean(1).tolist(),
            "gain": interval(gain),
            "vs_hand": interval(grouped(success - scores["hand"], groups)),
            "regret": float(census["oracle"] - success.mean()),
            "accuracy": float(success.sum() / len(kept)) if kept else None,
            "abstention": 1 - len(kept) / n,
            "actions": dict(Counter(r["action"] or "abstain" for r in flat)),
            "failures": dict(Counter(r["reason"] for r in flat if not r["success"])),
        }
        if census["headroom"] > 0:
            item["recovered"] = float(gain.mean() / census["headroom"])
        if kept and "outcome" in kept[0]:
            if any("outcome" not in r for r in kept):
                raise ValueError("incomplete measured arm")
            cpu = sum(r["routing"] + r["cpu"] for r in flat)
            item.update(
                cpu=cpu / n,
                router=sum(r["routing"] for r in flat) / n,
                per_success=cpu / float(success.sum()) if success.sum() else None,
                peak_rss=max(r["rss"] for r in flat),
            )
        for field in ("calls", "expansions", "candidates"):
            item[field] = sum(r.get(field, 0) for r in flat) / n
        if domain == "clock" and kept:
            stable = [r for r in kept if r["stable"]]
            item["stability"] = len(stable) / len(kept)
            if stable:
                item["physical_median"] = {
                    k: float(np.median([r["metrics"][k] for r in stable]))
                    for k in stable[0]["metrics"]
                }
        if flat[0]["p"] is not None:
            p = np.array([r["p"] for r in flat])
            actual = np.tile(y, (len(batches), 1))
            item["all"] = calibration(p, actual)
            item["per_action"] = {
                a: calibration(p[:, i], actual[:, i]) for i, a in enumerate(names)
            }
            if kept:
                confidence = np.array([r["p"][names.index(r["action"])] for r in kept])
                hits = np.array([r["success"] for r in kept])
                item["selected"] = calibration(confidence, hits)
                if key in ("metis", "calibrated"):
                    item["risk"] = risk_curve(confidence, hits)
        policies[key] = item
    paired = grouped(scores["metis"] - scores["fixed"], groups)
    net = policies["metis"]
    label_cpu = sum(summary(domain, dev[k], best)["cpu"] for k in dev)
    fit_cpu = sum(run["fit"][-1]["cpu"] for run in runs if run["arm"] == "metis") / len(
        scores["metis"]
    )
    saved = policies["fixed"]["cpu"] - net["cpu"]
    primary = {
        "p": sign_test(paired),
        "blocks": paired.tolist(),
        "interval": interval(paired),
        "vs_controls": {
            k: interval(grouped(scores["metis"] - scores[k], groups))
            for k in (
                "uniform",
                "cheapest",
                "nearest",
                "tree",
                "hand",
                "logistic",
                "mlp",
                "half",
            )
        },
        "label_cpu": label_cpu,
        "fit_cpu": fit_cpu,
        "saved": saved,
        "break_even": int(np.ceil((label_cpu + fit_cpu) / saved)) if saved > 0 else None,
        "constant": calibration(np.broadcast_to(base, y.shape), y),
    }
    return {"policies": policies, "census": census, "primary": primary}
