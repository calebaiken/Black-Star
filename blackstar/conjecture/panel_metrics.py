"""Instance denominators, censored search times, clustered paired comparisons."""

from collections import Counter, defaultdict
from statistics import mean, median

import numpy as np
from scipy.stats import binomtest


def score(trial, k=None):
    ev = trial["events"] if k is None else trial["events"][:k]
    prefix_capped = k is not None and len(ev) == k
    elapsed = ev[-1][8] if prefix_capped else trial["elapsed_s"]
    hits = [(i + 1, p) for i, p in enumerate(ev) if p[2] == "verified"]
    statuses = Counter(p[2] for p in ev)
    calls = sum(statuses[s] for s in ("refuted", "verified", "late_grade"))
    graded = statuses["verified"] + statuses["refuted"]
    calibration = [[0, 0.0, 0] for _ in range(10)]
    brier = claimed = false = 0
    for p in ev:
        conf = p[1]
        if conf is not None and p[2] in ("refuted", "verified"):
            truth = int(p[2] == "verified")
            cell = calibration[min(9, int(10 * conf))]
            cell[0] += 1
            cell[1] += conf
            cell[2] += truth
            brier += (conf - truth) ** 2
            if conf >= 0.5:
                claimed += 1
                false += 1 - truth
    rank = hits[0][0] if hits else None
    event_t = hits[0][1][8] if hits else None
    return {
        **{
            k: trial[k]
            for k in (
                "id",
                "domain",
                "split",
                "family",
                "parent",
                "seed",
                "method",
                "reachability",
                "grammar_size",
                "pool_scored",
            )
        },
        "budget": f"K{k}" if k is not None else "clock",
        "raw": len(ev),
        "unique": len({tuple(p[0]) for p in ev if p[0] is not None}),
        "duplicate": statuses["duplicate"],
        "invalid": statuses["invalid"],
        "rejected": len(ev) - len(hits),
        "verifier_calls": calls,
        "graded": graded,
        "verified": len(hits),
        "refuted": statuses["refuted"],
        "hit": int(bool(hits)),
        "first_rank": rank,
        "rr": 1 / rank if rank else 0.0,
        "restricted_rank": rank or (k + 1 if k is not None else len(ev) + 1),
        "prefix_hit": int(any(p[3] and p[2] != "late_grade" for p in ev)),
        "stress_hit": int(any(p[4] and p[2] != "late_grade" for p in ev)),
        "known_identity": int(trial["domain"] == "A" and bool(hits)),
        "planted": int(any(p[5] for _, p in hits)),
        "independent": sum(p[6] for _, p in hits),
        "independent_of_plant": int(any(p[7] for _, p in hits)),
        "discovered_atoms": sum(len(p[0]) for _, p in hits),
        "abstained": int(not ev),
        "timeout": int(trial["timeout"] and k is None),
        "censored": int(not hits),
        "first_valid_s": event_t,
        "observed_time_s": event_t if hits else min(elapsed, trial["seconds"] or elapsed),
        "restricted_time_s": (event_t if hits else trial["seconds"]) if k is None else None,
        "wall_s": elapsed,
        "inference_cpu_s": ev[-1][9] if prefix_capped else trial["inference_cpu_s"],
        "total_cpu_s": ev[-1][13] if prefix_capped else trial["total_cpu_s"],
        "generation_s": ev[-1][10] if prefix_capped else trial["generation_wall_s"],
        "verification_cpu_s": ev[-1][11] if prefix_capped else trial["verification_cpu_s"],
        "verification_s": ev[-1][12] if prefix_capped else trial["verification_wall_s"],
        "bins": calibration,
        "brier_sum": brier,
        "confident": claimed,
        "false_claims": false,
    }


def ratio(a, b):
    return a / b if b else None


def aggregate(rows):
    def total(k):
        return sum(r[k] for r in rows)

    n = len(rows)
    reach = Counter(r["reachability"] for r in rows)
    bins = np.sum([r["bins"] for r in rows], axis=0)
    calibrated = float(bins[:, 0].sum())
    cpu = total("total_cpu_s")
    raw = total("raw")
    verified = total("verified")
    return {
        "instances": n,
        "reachable": reach["reachable"],
        "unreachable": reach["unreachable"],
        "unknown": reach["unknown"],
        "discovery": total("hit") / n,
        "conditional_discovery": ratio(
            sum(r["hit"] for r in rows if r["reachability"] == "reachable"), reach["reachable"]
        ),
        "mean_reciprocal_rank": total("rr") / n,
        "raw": raw,
        "unique": total("unique"),
        "invalid": total("invalid"),
        "duplicates": total("duplicate"),
        "rejected": total("rejected"),
        "verifier_calls": total("verifier_calls"),
        "successful_instances": total("hit"),
        "verified": verified,
        "prefix_compatible": total("prefix_hit"),
        "stress_screened": total("stress_hit"),
        "known_identity": total("known_identity"),
        "planted_recoveries": total("planted"),
        "independent_discoveries": total("independent"),
        "independent_of_plant": total("independent_of_plant"),
        "precision_per_raw": ratio(verified, raw),
        "false_discovery_rate_at_half": ratio(total("false_claims"), total("confident")),
        "verification_failure_rate": ratio(
            total("verifier_calls") - verified, total("verifier_calls")
        ),
        "cpu_minute_discoveries": ratio(60 * total("hit"), cpu),
        "censored": total("censored"),
        "observed_at_risk_s": total("observed_time_s"),
        "mean_restricted_time_s": mean(r["restricted_time_s"] for r in rows)
        if rows[0]["budget"] == "clock"
        else None,
        "mean_verified_atoms": ratio(total("discovered_atoms"), verified),
        "exhaustive_to_raw_ratio": ratio(total("grammar_size"), raw),
        "pool_scores": total("pool_scored"),
        "calibrated": int(calibrated),
        "brier": ratio(total("brier_sum"), calibrated),
        "ece": ratio(float(abs(bins[:, 1] - bins[:, 2]).sum()), calibrated),
        "confidence_coverage": ratio(total("confident"), calibrated),
        "no_submission_rate": total("abstained") / n,
        "timeout_rate": total("timeout") / n,
        "inference_cpu_s": total("inference_cpu_s"),
        "generation_wall_s": total("generation_s"),
        "verification_wall_s": total("verification_s"),
        "verification_cpu_s": total("verification_cpu_s"),
        "total_wall_s": total("wall_s"),
        "total_cpu_s": cpu,
        "abstention_risk_at_half": ratio(
            total("refuted") - total("false_claims"), calibrated - total("confident")
        )
        if calibrated
        else None,
    }


def summarize(rows, keys):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    return [{**dict(zip(keys, k)), **aggregate(v)} for k, v in sorted(groups.items())]


def interval(pairs, draws=999):
    """One effect per parent and paired seed. Resample families, parents and shared seeds."""
    families = defaultdict(lambda: defaultdict(dict))
    for family, parent, seed, value in pairs:
        families[family][parent][seed] = value
    arrays = [
        np.array([[v[s] for s in sorted(v)] for v in parents.values()])
        for parents in families.values()
    ]
    effects = [float(np.mean(a)) for a in arrays]
    rng = np.random.default_rng(75109)
    estimates = []
    for _ in range(draws):
        seeds = rng.integers(arrays[0].shape[1], size=arrays[0].shape[1])
        sampled = []
        for i in rng.integers(len(arrays), size=len(arrays)):
            a = arrays[i]
            sampled.append(a[rng.integers(len(a), size=len(a))][:, seeds].mean())
        estimates.append(np.mean(sampled))
    positive = sum(v > 0 for v in effects)
    nonzero = sum(v != 0 for v in effects)
    p = binomtest(positive, nonzero, 0.5, alternative="greater").pvalue if nonzero else 1.0
    return {
        "families": len(arrays),
        "parents": sum(len(a) for a in arrays),
        "paired_seed_parent_records": len(pairs),
        "mean_effect": mean(effects),
        "median_family_effect": median(effects),
        "group_bootstrap_95": np.quantile(estimates, [0.025, 0.975]).tolist(),
        "sign_test_p": p,
    }


def contrasts(rows, primary):
    lookup = {(r["domain"], r["method"], r["id"], r["seed"], r["budget"]): r for r in rows}
    tests = []
    for domain in ("A", "B"):
        for h, a, bs, metric, budget in (
            ("H1", "A8", ("A0", "uniform", "shortest"), "hit", primary),
            ("H3", "A6", ("A3", "A4", "A5"), "hit", primary),
            ("H4", "A7", ("A5",), "hit", primary),
            ("H4", "A8", ("A6",), "hit", primary),
            ("H5", "A8", ("A0", "uniform", "shortest"), "restricted_rank", primary),
            ("H6", "A8", ("A0", "uniform", "shortest"), "hit", "clock"),
        ):
            for b in bs:
                pairs = []
                for r in rows:
                    if (r["domain"], r["method"], r["budget"]) != (domain, a, budget) or r[
                        "split"
                    ] not in ("S2", "S3", "S4"):
                        continue
                    control = lookup[domain, b, r["id"], r["seed"], budget]
                    diff = (r[metric] - control[metric]) * (-1 if h == "H5" else 1)
                    pairs.append((r["family"], r["parent"], r["seed"], diff))
                tests.append(
                    {
                        "hypothesis": h,
                        "domain": domain,
                        "method": a,
                        "control": b,
                        "budget": budget,
                        **interval(pairs),
                    }
                )
    peak = 0.0
    for i, r in enumerate(sorted(tests, key=lambda r: r["sign_test_p"])):
        peak = max(peak, min(1.0, (len(tests) - i) * r["sign_test_p"]))
        r["holm_p"] = peak
    return tests
