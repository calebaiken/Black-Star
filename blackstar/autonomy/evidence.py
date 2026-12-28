"""Score published predictions. No fitting, model construction or inference in this module."""

import math
import statistics
import time
from collections import defaultdict

from ..composition.analysis import paired, summarize, table
from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..geometry.records import publish, read, require_hash
from ..geometry.tasks import memory_check


def collapse(observations):
    """One weight per group. Never silently condition a primary endpoint on a success."""
    groups = defaultdict(list)
    for row in observations:
        key = tuple(row[k] for k in ("panel", "arm", "seed", "group"))
        if not all(isinstance(k, str) and k for k in (*key[:2], key[3])):
            raise ValueError("missing panel, arm or group")
        groups[key].append(row)
    if not groups:
        raise ValueError("empty result")
    result = {}
    for key, records in sorted(groups.items()):
        (stratum,) = {r.get("stratum", "all") for r in records}
        metrics = {}
        for k in sorted({k for r in records for k in r["metrics"]}):
            values = [r["metrics"].get(k) for r in records]
            present = [x for x in values if x is not None]
            if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in present):
                raise ValueError(f"invalid metric {k}")
            metrics[k] = statistics.fmean(present) if present else None
            if len(present) < len(values):
                metrics[k + "_coverage"] = len(present) / len(values)
        result[key] = {
            "stratum": stratum,
            "views": len(records),
            "metrics": metrics,
        }
    return result


def compare(
    groups, seeds, config, panel, arm, reference, metric, higher, priority="diagnostic"
):
    """Align entire panels and their views. Share a deterministic prediction across seeds."""
    index = defaultdict(dict)
    for (p, a, s, g), value in groups.items():
        if p == panel and a in (arm, reference):
            index[a, s][g] = value
    keys = None
    differences = []
    for seed in seeds:
        pair = []
        for name in (arm, reference):
            if (name, seed) in index and (name, 0) in index:
                raise ValueError("ambiguous control")
            rows = index.get((name, seed), index.get((name, 0)))
            if not rows:
                raise ValueError(f"missing {panel} {name} for {seed}")
            current = [(g, r["stratum"], r["views"]) for g, r in sorted(rows.items())]
            if keys is not None and current != keys:
                raise ValueError("unpaired groups, strata or views")
            keys = current
            values = []
            for g, _, _ in keys:
                m = rows[g]["metrics"]
                if m.get(metric) is None or m.get(metric + "_coverage", 1) != 1:
                    raise ValueError(f"incomplete primary endpoint {metric}")
                values.append(m[metric])
            pair.append(values)
        differences.append([x - y for x, y in zip(*pair, strict=True)])
    stats = paired(differences, seeds, config, higher=higher, strata=[k[1] for k in keys])
    interval = stats["interval"]
    stats["supported"] = (
        None if not interval else (interval[0] > 0 if higher else interval[1] < 0)
    )
    return {
        "panel": panel,
        "arm": arm,
        "reference": reference,
        "metric": metric,
        "priority": priority,
        **stats,
    }


def report(output, groups, plan, stage, contrasts):
    """Keep missingness on secondary metrics. Means weight seeds equally."""
    rows = [
        {"panel": p, "arm": a, "seed": s, **r["metrics"]} for (p, a, s, _), r in groups.items()
    ]
    individual = []
    for row in summarize(rows, ["panel", "arm", "seed"]):
        row["groups"] = row.pop("runs")
        individual.append(row)
    table(output / "per_seed.csv", individual)
    table(output / "means.csv", summarize(individual, ["panel", "arm"]))
    effects = []
    for spec in contrasts:
        effects.append(
            compare(groups, plan["stages"][stage]["seeds"], plan["bootstrap"], *spec)
        )
    publish(output / "effects.json.gz", effects)
    table(
        output / "paired.csv",
        (
            {
                **{
                    k: v
                    for k, v in e.items()
                    if k not in ("interval", "shape", "seed_differences")
                },
                "groups": e["shape"][1],
                "low": e["interval"][0] if e["interval"] else None,
                "high": e["interval"][1] if e["interval"] else None,
                **{"seed_" + k: v for k, v in e["seed_differences"].items()},
            }
            for e in effects
        ),
    )
    return {"effects": len(effects), "effects_sha256": sha(effects)}


def analyze(locked, directory, output, module, jobs):
    """Authenticate every job before bringing separate labels into the analysis."""
    start = time.process_time()
    run = locked.run
    data = locked.test_data()
    manifest = read(directory / "complete.json")
    spec = read(directory / "plan.json")
    if set(manifest) != set(jobs) or spec != {
        "lock_sha256": locked.digest,
        "test_sha256": sha(data),
        "jobs": list(jobs),
    }:
        raise ValueError("inconsistent inference jobs")
    for job, info in manifest.items():
        if info["file_sha256"] != file_sha(directory / f"{job}.json.gz"):
            raise ValueError("changed inference output")
    labels = run.study.data(run.stage, "reference")
    observations = []
    for job, (name, seed, snapshot) in jobs.items():
        unit = read(directory / f"{job}.json.gz")
        meta = unit["record"]
        if (
            meta["job"] != job
            or meta["plan_sha256"] != sha(spec)
            or manifest[job] != {**meta, "file_sha256": manifest[job]["file_sha256"]}
        ):
            raise ValueError("changed job specification")
        require_hash(unit["outputs"], meta["outputs_sha256"], "inference")
        for row in module.observe(
            run.plan, name, snapshot, data, labels, unit["outputs"], run.development
        ):
            observations.append({**row, "seed": seed})
        memory_check()
    groups = collapse(observations)
    path = directory / "observations.json.gz"
    if path.exists():
        require_hash(read(path), sha(observations), "first observations")
    else:
        publish(path, observations)
    results = report(output, groups, run.plan, run.stage, module.contrasts(run.plan, run.stage))
    extra = module.diagnostics(observations, output) if hasattr(module, "diagnostics") else {}
    publish(output / "inference.json.gz", manifest)
    analysis = {
        "lock_sha256": locked.digest,
        "test_sha256": sha(data),
        "inference_cpu_s": sum(r["cpu_s"] for r in manifest.values()),
        "peak_inference_bytes": max(r["peak_bytes"] for r in manifest.values()),
        "analysis_cpu_s": time.process_time() - start,
        "peak_analysis_bytes": memory_check(),
        "outputs_sha256": sha({k: v["outputs_sha256"] for k, v in manifest.items()}),
        "observations_sha256": sha(observations),
        "rows": len(observations),
        "group_cells": len(groups),
        "diagnostics": extra,
        **results,
    }
    publish(output / "analysis.json", analysis)
    return analysis
