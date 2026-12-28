"""Recount immutable query receipts. Write compact statistical and cost tables once."""

import csv
import io
from collections import defaultdict
from math import ceil
from statistics import mean, median

from ..geometry.records import publish, publish_bytes, read
from .ir import identifier
from .panel_metrics import aggregate, contrasts, score, summarize
from .panel_models import MAIN, SECONDARY
from .panel_run import fit_id, registered, validate_lock
from .panels import ATOMS


def csv_table(path, rows):
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish_bytes(path, buffer.getvalue().encode())


def survival(rows):
    times = defaultdict(lambda: [0, 0])
    for r in rows:
        times[r["observed_time_s"]][r["censored"]] += 1
    at_risk = len(rows)
    survival = 1.0
    median_time = None
    for t, (events, censored) in sorted(times.items()):
        survival *= 1 - events / at_risk
        if median_time is None and survival <= 0.5:
            median_time = t
        at_risk -= events + censored
    return median_time


def report(design, root):
    plan, _static = registered(design)
    seal = validate_lock(root, plan)
    post = read(root / "challenge.json")
    records = [*read(design / "static.json.gz"), *post["examples"]]
    meta = {r["id"]: r for r in records}
    target = root / "report"
    target.mkdir(exist_ok=False)
    costs = []
    rows = []
    raw_digests = {}
    trial_count = 0
    primary = f"K{plan['primary_k']}"
    for domain in ATOMS:
        for name in (*MAIN, *SECONDARY):
            for seed in plan["seeds"]:
                key = fit_id(domain, name, seed)
                resource = read(root / "costs" / (key + ".json"))
                traces = read(root / "trials" / (key + ".json.gz"))
                trial_count += len(traces)
                raw_digests[key] = identifier(traces)
                expected = {
                    (r["id"], clock)
                    for r in records
                    if r["domain"] == domain
                    and (
                        (name in MAIN and r["split"].startswith("S"))
                        or (r["split"] == "validation" and (name in SECONDARY or name == "A8"))
                    )
                    for clock in (False, True)
                }
                for trial in traces:
                    expected.remove((trial["id"], trial["seconds"] is not None))
                    if (
                        trial["method"] != name
                        or trial["seed"] != seed
                        or trial["domain"] != domain
                    ):
                        raise ValueError("misbound trial")
                    if trial["cap"] and len(trial["events"]) > trial["cap"]:
                        raise ValueError("raw budget exceeded")
                    for k in plan["raw_budgets"] if trial["cap"] else [None]:
                        r = score(trial, k)
                        if k and r["verifier_calls"] > k:
                            raise ValueError("verifier budget exceeded")
                        if (
                            k is None
                            and r["first_valid_s"] is not None
                            and r["first_valid_s"] > plan["wall_seconds"]
                        ):
                            raise ValueError("late discovery credited")
                        r["novelty"] = meta[r["id"]]["novelty"]
                        r["latent_effective_rank"] = resource["latent_effective_rank"].get(
                            r["split"]
                        )
                        rows.append(r)
                if expected:
                    raise ValueError("incomplete panel")
                f = resource["training"] or {}
                costs.append(
                    {
                        **{
                            k: resource[k]
                            for k in (
                                "domain",
                                "method",
                                "seed",
                                "checkpoint",
                                "setup_cpu_s",
                                "setup_wall_s",
                                "evaluation_peak_mib",
                                "evaluation_worker_wall_s",
                            )
                        },
                        **{
                            k: f.get(k, 0)
                            for k in (
                                "parameters",
                                "gradient_trained_parameters",
                                "training_examples",
                                "optimizer_steps",
                                "training_exposure",
                                "training_cpu_s",
                                "training_wall_s",
                                "optimizer_cpu_s",
                            )
                        },
                        "training_peak_mib": f.get("peak_mib"),
                        "latent_effective_rank": resource["latent_effective_rank"],
                    }
                )
    publish(target / "instance_metrics.json.gz", rows)
    publish(target / "trace_index.json", raw_digests)
    publish(target / "resources.json.gz", costs)
    by = summarize(rows, ("domain", "method", "budget", "split", "family", "seed"))
    csv_table(target / "by_family_seed.csv", by)
    seed_groups = defaultdict(list)
    for r in rows:
        seed_groups[r["domain"], r["method"], r["budget"], r["split"], r["seed"]].append(r)
    summary = defaultdict(list)
    for k, group in seed_groups.items():
        summary[k[:-1]].append(aggregate(group)["discovery"])
    seed_stats = [
        {
            **dict(zip(("domain", "method", "budget", "split"), k)),
            "mean_discovery": mean(v),
            "median_discovery": median(v),
            "seeds": len(v),
        }
        for k, v in sorted(summary.items())
    ]
    csv_table(target / "seed_summary.csv", seed_stats)
    gaps = []
    amortization = []
    for d in ATOMS:
        for name in MAIN:
            for s in plan["seeds"]:
                for b in (primary, "clock"):
                    familiar = aggregate(seed_groups[d, name, b, "S0", s])["discovery"]
                    structural = mean(
                        aggregate(seed_groups[d, name, b, g, s])["discovery"]
                        for g in ("S2", "S3", "S4")
                    )
                    gaps.append(
                        {
                            "domain": d,
                            "method": name,
                            "seed": s,
                            "budget": b,
                            "S0": familiar,
                            "S2_S4": structural,
                            "gap": familiar - structural,
                        }
                    )
                group_rows = [
                    r
                    for split in (f"S{i}" for i in range(8))
                    for r in seed_groups[d, name, primary, split, s]
                ]
                control = [
                    r
                    for split in (f"S{i}" for i in range(8))
                    for r in seed_groups[d, "A0", primary, split, s]
                ]
                cost = next(
                    c for c in costs if (c["domain"], c["method"], c["seed"]) == (d, name, s)
                )
                upfront = cost["training_cpu_s"] + cost["setup_cpu_s"]
                per = mean(r["total_cpu_s"] for r in group_rows)
                saving = mean(r["total_cpu_s"] for r in control) - per
                base = next(
                    c for c in costs if (c["domain"], c["method"], c["seed"]) == (d, "A0", s)
                )
                amortization.append(
                    {
                        "domain": d,
                        "method": name,
                        "seed": s,
                        "upfront_cpu_s": upfront,
                        "cpu_s_per_case": per,
                        "cpu_s_at_100_cases": upfront + 100 * per,
                        "break_even_cases_vs_A0": max(
                            0, ceil((upfront - base["setup_cpu_s"]) / saving)
                        )
                        if saving > 0
                        else None,
                        "discoveries_per_cpu_minute_including_fit": 60
                        * sum(r["hit"] for r in group_rows)
                        / (upfront + per * len(group_rows)),
                    }
                )
    csv_table(target / "generalization.csv", gaps)
    csv_table(target / "amortization.csv", amortization)
    ci = contrasts(rows, primary)
    for r in ci:
        diff = []
        for s in plan["seeds"]:
            differences = []
            for g in ("S2", "S3", "S4"):
                a = seed_groups[r["domain"], r["method"], r["budget"], g, s]
                b = seed_groups[r["domain"], r["control"], r["budget"], g, s]
                metric = "restricted_rank" if r["hypothesis"] == "H5" else "hit"
                differences.append(
                    (mean(x[metric] for x in a) - mean(x[metric] for x in b))
                    * (-1 if metric == "restricted_rank" else 1)
                )
            diff.append(mean(differences))
        r["per_seed_differences"] = dict(zip(map(str, plan["seeds"]), diff))
    publish(target / "paired_contrasts.json", ci)
    h2 = [
        r
        for r in rows
        if r["method"] == "A8"
        and r["budget"] == primary
        and r["split"] in ("S2", "S3", "S4")
        and r["novelty"] == "N2"
    ]
    h2_counts = {
        (d, s, g): sum(
            r["planted"] for r in h2 if (r["domain"], r["seed"], r["split"]) == (d, s, g)
        )
        for d in ATOMS
        for s in plan["seeds"]
        for g in ("S2", "S3", "S4")
    }
    decisions = {
        h: all(
            r["mean_effect"] > 0 and r["group_bootstrap_95"][0] > 0 and r["holm_p"] < 0.05
            for r in ci
            if r["hypothesis"] == h
        )
        for h in ("H1", "H3", "H4", "H5", "H6")
    }
    decisions["H2"] = all(h2_counts.values())
    time_rows = []
    for key, group in sorted(seed_groups.items()):
        if key[2] == "clock":
            time_rows.append(
                {
                    **dict(zip(("domain", "method", "budget", "split", "seed"), key)),
                    "events": sum(r["hit"] for r in group),
                    "censored": sum(r["censored"] for r in group),
                    "km_median_s": survival(group),
                    "restricted_mean_s": mean(r["restricted_time_s"] for r in group),
                }
            )
    csv_table(target / "time_to_discovery.csv", time_rows)
    result = {
        "registration": identifier(plan),
        "fit_lock": identifier(seal),
        "challenge": identifier(post),
        "fits": len(seal["fits"]),
        "trials": trial_count,
        "seeds": plan["seeds"],
        "criteria": decisions,
        "H2_by_domain_seed_split": {str(k): v for k, v in h2_counts.items()},
        "H7": "deferred",
        "novelty_review": "synthetic planted recoveries; no N3 claims",
    }
    publish(target / "outcome.json", result)
