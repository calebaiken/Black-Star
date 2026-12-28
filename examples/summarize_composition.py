"""Index first preregistered comparisons, stage costs and same-stack reruns.

This is a reporting utility. It does not score predictions or refit a model.
"""

import argparse
import csv
import json
from pathlib import Path

from .repeat_composition import RESULTS, digest, load, read, require

STUDIES = ("algebra", "physics", "manifold", "proof", "locality", "restoring")
STAGES = ("pilot", "confirm")


def contrasts(study, stage, report):
    for key in sorted(report["primary"], key=lambda x: int(x[1:])):
        p = report["primary"][key]
        seeds = report["seeds"]
        paired = p["seed_differences"]
        require(set(map(str, seeds)) == set(paired), "missing paired difference")
        direction = p.get("direction", "lower")
        require(
            direction in {"higher", "lower"}
            and (p["mean"] < 0 if direction == "lower" else p["mean"] > 0) == p["supported"],
            f"wrong direction for {key}",
        )
        require(
            abs(sum(paired.values()) / len(seeds) - p["mean"]) < 1e-10,
            f"wrong paired mean for {key}",
        )
        yield {
            "study": study,
            "stage": stage,
            "id": key,
            "population": p.get("population", "S1 and S2"),
            "endpoint": p.get("endpoint", "nrmse"),
            "budget": p.get(
                "budget", {"manifold": "32 steps", "proof": "9 nodes"}.get(study, "last")
            ),
            "direction": direction,
            "first": p["first"],
            "second": p["second"],
            "first_mean": p["first_mean"],
            "second_mean": p["second_mean"],
            "difference": p["mean"],
            "seed_sd": p["sd"],
            "lower_95": p["interval"][0],
            "upper_95": p["interval"][1],
            "direction_met": p["supported"],
            "seeds": " ".join(map(str, seeds)),
            **{f"difference_{i + 1}": paired[str(s)] for i, s in enumerate(seeds)},
        }


def summarize(study, stage):
    base = RESULTS / study
    replay = read(base / "repeat.json")[stage]
    if study == "manifold":
        lock, fits = {}, []
        report = read(base / stage / "analysis.json")
        for key in ("paths_sha256", "score_sha256"):
            require(report[key] == replay[key], f"changed {key}")
        require(report["paths"] == replay["identical_paths"], "wrong path count")
    else:
        lock, fits, report = load(base / stage)
        require(replay["first_lock_sha256"] == digest(lock), "changed lock")
        require(replay["identical_output_sha256"] == report["outputs_sha256"], "outputs")
        require(replay["identical_weight_digests"] == lock["checkpoints"], "checkpoints")
        require(
            len(fits)
            == replay["identical_fits_excluding_resources_resume_and_file_encoding"]
            == lock["fits"],
            "fits",
        )
        require(replay["updates"] == lock["updates"], "training budget")
    row = {
        "study": study,
        "stage": stage,
        "fits": len(fits),
        "updates": lock.get("updates", 0),
        "presentations": sum(f["presentations"] for f in fits),
        "labels": sum(f["labels"] for f in fits),
        "min_parameters": min((f["parameters"] for f in fits), default=0),
        "max_parameters": max((f["parameters"] for f in fits), default=0),
        "checkpoints": lock.get("checkpoints", 0),
        "fit_elapsed_s": lock.get("fit_elapsed_s", 0),
        "update_cpu_s": lock.get("update_cpu_s", 0),
        "inference_cpu_s": report.get("inference_cpu_s", 0),
        "analysis_cpu_s": report.get("analysis_cpu_s", 0),
        "geodesic_cpu_s": report.get("cpu_s", 0),
        "peak_bytes": max(
            lock.get("peak_training_bytes", 0),
            lock.get("audit_peak_bytes", 0),
            report.get("peak_inference_bytes", 0),
            report.get("peak_analysis_bytes", 0),
            report.get("peak_bytes", 0),
        ),
        "restarted_fits": replay.get("restarted_fits", 0),
        "identical_weight_digests": replay.get("identical_weight_digests", 0),
        "identical_checkpoint_files": replay.get("identical_checkpoint_files", 0),
        "identical_paths": replay.get("identical_paths", 0),
        "repeat_peak_bytes": replay["repeat_peak_bytes"],
    }
    return row, list(contrasts(study, stage, report))


def index():
    costs, comparisons = [], []
    for study in STUDIES:
        for stage in STAGES:
            row, pairs = summarize(study, stage)
            costs.append(row)
            comparisons.extend(pairs)
    totals = {
        k: sum(row[k] for row in costs)
        for k in costs[0]
        if k
        not in {
            "study",
            "stage",
            "labels",
            "min_parameters",
            "max_parameters",
            "peak_bytes",
            "repeat_peak_bytes",
        }
    }
    for key in ("peak_bytes", "repeat_peak_bytes", "max_parameters"):
        totals[key] = max(r[key] for r in costs)
    totals["min_parameters"] = min(r["min_parameters"] for r in costs if r["fits"])
    ids = {}
    for stage in STAGES:
        ids[stage] = [row["id"] for row in comparisons if row["stage"] == stage]
        require(len(set(ids[stage])) == len(ids[stage]), "duplicate result")
    require(ids["pilot"] == ids["confirm"], "missing endpoint")
    return (
        {
            "studies": list(STUDIES),
            "stages": list(STAGES),
            "primary_ids": ids["confirm"],
            "totals": totals,
        },
        costs,
        comparisons,
    )


def write(output):
    summary, resources, pairs = index()
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("contrasts", pairs), ("resources", resources)):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (output / f"{name}.csv").open("x", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    body = json.dumps(summary, sort_keys=True, indent=2, allow_nan=False)
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as f:
        print(body, file=f)
    print(body)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    write(parser.parse_args().output)
