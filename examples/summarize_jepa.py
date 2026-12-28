"""Rebuild joint exposure, cost, objective gradient and effect tables from the public records."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from blackstar.composition.analysis import table
from blackstar.geometry.records import publish
from blackstar.jepa.design import STUDIES

from .composition_checks import table as read_table
from .repeat_composition import load, read

ROOT = Path("results/jepa")


def usage(result, phase, plan, fits):
    ratios = defaultdict(list)
    baseline = {
        (row["extra"]["system"], row["seed"]): row
        for row in fits
        if row["extra"]["arm"] == "base"
    }
    for r in fits:
        spec = r["extra"]
        system, arm, seed = spec["system"], spec["arm"], r["seed"]
        base = baseline[system, seed]
        keys = {"stage": phase, "system": system, "arm": arm, "seed": seed}
        defined = []
        scales = []
        for event in r["objective_gradients"]:
            result["gradient_trace"].append({**keys, **event})
            if event["cosine"] is not None:
                defined.append(event["cosine"])
            if event["primary_norm"] > 0:
                scales.append(event["weighted_norm"] / event["primary_norm"])
        result["fits"].append(
            {
                **keys,
                "lambda": spec["options"]["weight"],
                "trainable": r["parameters"],
                "deployed": base["parameters"],
                "extra_trainable": r["parameters"] - base["parameters"],
                "ema_parameters": r.get("target_parameters", 0),
                "presentations": r["presentations"],
                "labels": r["labels"],
                "aux_vectors": spec["auxiliary_vectors"],
                "fit_elapsed_s": r["fit_elapsed_s"],
                "peak_bytes": r["peak_bytes"],
                "defined_cosines": len(defined),
                "mean_cosine": fmean(defined) if defined else None,
                "conflict_fraction": fmean(x < 0 for x in defined) if defined else None,
                "median_scaled_ratio": median(scales) if scales else None,
                "backbone_start": r["backbone_start"],
                "backbone_final": r["backbone_final"],
                "order_sha256": r["order_sha256"],
                "optimizer_sha256": r["optimizer_sha256"],
                "rng_sha256": r["rng_sha256"],
            }
        )
        for budget, cost in r["snapshot_cpu_s"].items():
            ratio = cost / base["snapshot_cpu_s"][budget]
            steps = r["snapshots"][budget]
            result["cost"].append(
                {
                    **keys,
                    "budget": budget,
                    "updates": steps,
                    "train_cpu_s": cost,
                    "cpu_us_per_presentation": 1e6 * cost / (steps * r["settings"]["batch"]),
                    "ratio_to_base": ratio,
                }
            )
            ratios[system, arm, budget].append((seed, ratio))
    config = plan["bootstrap"]
    for (system, arm, budget), values in sorted(ratios.items()):
        data = np.log([x for _, x in sorted(values)])
        rng = np.random.default_rng(config["seed"])
        averages = rng.choice(data, (config["draws"], len(data))).mean(1)
        lo, hi = np.exp(np.percentile(averages, [2.5, 97.5]))
        result["overhead"].append(
            {
                "stage": phase,
                "system": system,
                "arm": arm,
                "budget": budget,
                "ratio": np.exp(data.mean()),
                "lower": lo,
                "upper": hi,
            }
        )


def skill(result, phase, plan, rows):
    for system, spec in plan["systems"].items():
        lag = max(spec["horizons"])
        for seed in plan["stages"][phase]["seeds"]:
            info = {"stage": phase, "system": system, "seed": seed, "lag": lag}
            for arm in ("joint", "detached"):
                row = next(
                    r
                    for r in rows
                    if r["system"] == system
                    and r["arm"] == arm
                    and r["budget"] == "last"
                    and r["panel"] == spec["primary"]
                    and int(r["seed"]) == seed
                )
                den = float(row[f"persistence_{lag}"])
                num = float(row[f"prediction_{lag}"])
                info[arm + "_error"] = num
                info[arm + "_persistence"] = den
                info[arm + "_skill"] = 1 - num / den if den > 1e-10 else None
                info[arm + "_score"] = float(row[spec.get("endpoint", "state_nrmse")])
            if info["joint_skill"] is not None and info["detached_skill"] is not None:
                info["skill_change"] = info["joint_skill"] - info["detached_skill"]
            info["score_change"] = info["joint_score"] - info["detached_score"]
            result["latent_skill"].append(info)


def build(output):
    result = defaultdict(list)
    for name in STUDIES:
        plan = read(Path(f"configs/jepa_{name}.json"))
        for phase in ("pilot", "confirm"):
            ledger = ROOT / name / phase
            lock, fits, report = load(ledger)
            result["stages"].append(
                {
                    "study": name,
                    "stage": phase,
                    **{
                        k: lock[k]
                        for k in (
                            "fits",
                            "updates",
                            "checkpoints",
                            "update_cpu_s",
                            "fit_elapsed_s",
                            "peak_training_bytes",
                        )
                    },
                    **{
                        k: report[k]
                        for k in (
                            "inference_cpu_s",
                            "analysis_cpu_s",
                            "peak_inference_bytes",
                            "peak_analysis_bytes",
                            "outputs_sha256",
                        )
                    },
                    "presentations": sum(r["presentations"] for r in fits),
                    "comparisons": len(report["effects"]),
                }
            )
            usage(result, phase, plan, fits)
            skill(result, phase, plan, read_table(ledger / "evaluation/per_seed.csv"))
            for key, d in report["effects"].items():
                fields = {
                    k: v
                    for k, v in d.items()
                    if k not in ("shape", "interval", "seed_differences")
                }
                if d["status"] == "complete":
                    fields.update(
                        {
                            "seeds": d["shape"][0],
                            "groups": d["shape"][1],
                            "lower": d["interval"][0],
                            "upper": d["interval"][1],
                        }
                    )
                    for seed, delta in d["seed_differences"].items():
                        result["paired"].append(
                            {
                                "study": name,
                                "stage": phase,
                                "id": key,
                                "seed": seed,
                                "difference": delta,
                            }
                        )
                result["contrasts"].append({"study": name, "stage": phase, "id": key, **fields})
    output.mkdir(exist_ok=False, parents=True)
    for kind, records in result.items():
        table(output / f"{kind}.csv", records)
    fields = (
        "fits",
        "updates",
        "checkpoints",
        "presentations",
        "comparisons",
        "update_cpu_s",
        "inference_cpu_s",
        "analysis_cpu_s",
    )
    total = {k: sum(r[k] for r in result["stages"]) for k in fields}
    total["max_bytes"] = max(
        v for r in result["stages"] for k, v in r.items() if k.endswith("_bytes")
    )
    total["confirm_ids"] = [r["id"] for r in result["contrasts"] if r["stage"] == "confirm"]
    publish(output / "summary.json", total)
    return total


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    print(build(p.parse_args().output))
