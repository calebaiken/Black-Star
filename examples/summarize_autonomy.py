"""Rebuild a compact, reader-facing account from the frozen first measurements."""

import argparse
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from blackstar.autonomy.design import ARCHIVE
from blackstar.autonomy.run import stage_directory
from blackstar.composition.analysis import table
from blackstar.geometry.records import publish, publish_bytes, read, require_hash

from .review_autonomy import require
from .review_autonomy import table as load_table

TITLES = {
    "programs": "A–B · Held-out product and chain",
    "reach": "A–B · Changing one distant leaf",
    "height": "A–B · Beyond the training height",
    "laws": "C · Identifying conditional forces",
    "response": "C · Weak repulsion",
    "signals": "D · Latent dynamics",
    "metrics": "E · Chart and metric learning",
    "search": "F · Composite derivations",
    "routes": "F · Longer derivations",
}
METRICS = {
    "verified": "verified",
    "joint": "whole plan",
    "pair_root": "both roots",
    "pair_verified": "both verified",
    "skill": "twin skill",
    "force_nrmse": "force NRMSE",
    "clipped_nrmse": "capped rollout",
    "state_nrmse": "state NRMSE",
    "circular_mse": "circular MSE",
    "reconstruction_192": "reconstruction",
    "metric_error": "relative metric error",
    "success": "proof success",
}
STAGES = ("pilot", "confirm")


def folder(study, stage):
    path = ARCHIVE / study / stage
    return path if study == "height" else path / "review"


def contrasts(study, stage):
    base = folder(study, stage)
    effects = read(base / "effects.json.gz")
    require_hash(effects, read(base / "analysis.json")["effects_sha256"], "effects")
    means = {(r["panel"], r["arm"]): r for r in load_table(base / "means.csv")}
    for row in effects:
        if row["priority"] != "primary":
            continue
        panel, arm, ref, metric = (row[k] for k in ("panel", "arm", "reference", "metric"))
        treated, control = [float(means[panel, key][metric]) for key in (arm, ref)]
        require(abs(treated - control - row["mean"]) <= 1e-12, "contrast mean")
        lo, hi = row["interval"]
        verdict = "inconclusive"
        if row["supported"]:
            verdict = "supports"
        elif hi < 0 if row["direction"] == "higher" else lo > 0:
            verdict = "opposite"
        yield {
            "study": study,
            "stage": stage,
            "panel": panel,
            "arm": arm,
            "reference": ref,
            "metric": metric,
            "direction": row["direction"],
            "arm_mean": treated,
            "reference_mean": control,
            "difference": row["mean"],
            "low": lo,
            "high": hi,
            "seed_sd": row["sd"],
            "groups": row["shape"][1],
            "verdict": verdict,
            "seed_ids": " ".join(row["seed_differences"]),
            **{f"delta_{j + 1}": v for j, v in enumerate(row["seed_differences"].values())},
        }


def fmt(x):
    return "0" if abs(x) < 1e-14 else f"{x:.5g}"


def contrast_table(stages):
    yield "# Paired primary comparisons"
    yield ""
    yield "Each difference is the named method’s mean minus the comparator’s mean. ↑ and ↓ mark"
    yield "the registered direction. Brackets contain the central 95% paired percentile interval"
    yield "from 4,000 crossed seed and whole-group resamples. The confirmation column uses five"
    yield "seeds. The pilot column uses three other seeds. All values are fractions or original"
    yield "metric units. [Full precision and individual differences](primary.csv) include both stages."
    yield ""
    yield "“Supports” requires the interval to exclude zero in the expected direction."
    yield "“Opposite” is a descriptive flag for an interval wholly on the other side."
    yield "Neither is a multiplicity-adjusted test. Constant differences give degenerate intervals."
    yield "Displayed magnitudes below 10⁻¹⁴ round to zero. Repeated views do not increase n."
    yield "For routes, n counts long motifs. For height, the same reach fits are reused."
    yield "The eight matched-auxiliary effects in signals form **one** joint criterion."
    yield ""
    yield "See the [protocol](../../../AUTONOMOUS_INTELLIGENCE_PROTOCOL.md), [follow-ups](../../../AUTONOMOUS_IDENTIFICATION_FOLLOWUPS.md)"
    yield "and [interpretation](../../../AUTONOMOUS_INTELLIGENCE_REPORT.md) for supplied controls and scope."
    for study, title in TITLES.items():
        yield ""
        yield f"## {title}"
        yield ""
        relative = folder(study, "confirm").relative_to(ARCHIVE).as_posix()
        yield f"[All confirmation endpoints](../{relative}/means.csv) · [Paired seed differences](../{relative}/paired.csv)"
        yield ""
        yield "| Panel (n) | Method / comparator | Endpoint | Pilot Δ | Confirmation means | Confirmation Δ [95%] | Direction |"
        yield "|---|---|---|---:|---:|---:|---|"
        pilot = [r for r in stages["pilot"] if r["study"] == study]
        final = [r for r in stages["confirm"] if r["study"] == study]
        for a, b in zip(pilot, final, strict=True):
            require(
                all(a[k] == b[k] for k in ("arm", "reference", "panel", "metric", "direction")),
                "changed comparison",
            )
            arrow = "↑" if b["direction"] == "higher" else "↓"
            text = METRICS[b["metric"]]
            yield (
                f"| `{b['panel']}` ({b['groups']}) | `{b['arm']}` / `{b['reference']}` | {text} {arrow} "
                f"| {fmt(a['difference'])} | {fmt(b['arm_mean'])} / {fmt(b['reference_mean'])} "
                f"| {fmt(b['difference'])} [{fmt(b['low'])}, {fmt(b['high'])}] | {b['verdict']} |"
            )


def training(study, stage):
    base = (
        ARCHIVE / "programs" / stage / "order" if study == "order" else ARCHIVE / study / stage
    )
    manifest = read(base / "lock/lock.json")
    rows = read(base / "lock/training.json.gz")
    require_hash(rows, manifest["training_sha256"], "fits")
    return manifest, rows


def resources(study, stage):
    analysis = {} if study == "order" else read(folder(study, stage) / "analysis.json")
    manifest, rows = ({}, []) if study == "height" else training(study, stage)
    peak = max(
        manifest.get("peak_training_bytes", 0),
        manifest.get("audit_peak_bytes", 0),
        analysis.get("peak_analysis_bytes", 0),
        analysis.get("peak_inference_bytes", 0),
    )
    return {
        "study": study,
        "stage": stage,
        "fits": len(rows),
        "updates": manifest.get("updates", 0),
        "presentations": sum(r["presentations"] for r in rows),
        "restarts": sum(r["resumed"] for r in rows),
        "checkpoints": manifest.get("checkpoints", 0),
        "update_cpu_s": manifest.get("update_cpu_s", 0),
        "fit_elapsed_s": manifest.get("fit_elapsed_s", 0),
        "inference_cpu_s": analysis.get("inference_cpu_s"),
        "analysis_cpu_s": analysis.get("analysis_cpu_s"),
        "peak_bytes": peak,
        "prediction_jobs": len(read(folder(study, stage) / "inference.json.gz"))
        if analysis
        else 0,
        "comparisons": analysis.get("effects", 0)
        if analysis
        else read(ARCHIVE / "programs" / stage / "order/review/summary.json")["effects"],
    }


def budgets(study, stage):
    _, rows = training(study, stage)
    groups = defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row)
    for name, fits in sorted(groups.items()):
        settings = fits[0]["settings"]
        costs = [r["snapshot_cpu_s"]["last"] for r in fits]
        require(all(r["settings"]["lr"] == settings["lr"] for r in fits), "unmatched arm")
        require(len({r["parameters"] for r in fits}) == 1, "parameter count changed")
        yield {
            "study": study,
            "stage": stage,
            "arm": name,
            "fits": len(fits),
            "parameters": fits[0]["parameters"],
            "steps": settings["steps"],
            "batch": settings["batch"],
            "lr": settings["lr"],
            "precision": settings["precision"],
            "presentations": fits[0]["presentations"],
            "supervision": fits[0]["extra"]["labels"],
            "labels_min": min(r["labels"] for r in fits),
            "labels_max": max(r["labels"] for r in fits),
            "auxiliary_vectors": fits[0]["extra"].get("auxiliary_vectors"),
            "update_cpu_mean_s": statistics.fmean(costs),
            "update_cpu_median_s": statistics.median(costs),
            "peak_process_bytes": max(r["peak_bytes"] for r in fits),
        }


def signal_profiles(stage):
    """Summarize within-fit diagnostics. Updates are correlated observations, not replicates."""
    _, rows = training("signals", stage)
    spectra = read(folder("signals", stage) / "spectra.json.gz")
    joint = {(s["arm"], s["seed"]): s for s in spectra if s["panel"] == "joint"}
    for row in sorted(rows, key=lambda r: (r["name"], r["seed"])):
        samples = row["objective_gradients"]
        require([g["step"] for g in samples] == [1, *range(10, 301, 10)], "gradient times")
        arm, seed = row["name"], row["seed"]
        cosines = [g["cosine"] for g in samples if g["cosine"] is not None]
        ratios = [g["weighted_norm"] / g["primary_norm"] for g in samples if g["primary_norm"]]
        record = joint.pop((arm, seed), {})
        require(bool(record) == (arm != "rotation"), "latent spectrum")
        yield {
            "stage": stage,
            "arm": arm,
            "seed": seed,
            "logged": len(samples),
            "encoder_cosines": len(cosines),
            "encoder_cosine_mean": statistics.fmean(cosines) if cosines else None,
            "conflict_fraction": statistics.fmean(c < 0 for c in cosines) if cosines else None,
            "gradient_ratio_mean": statistics.fmean(ratios) if ratios else None,
            "gradient_ratios": len(ratios),
            **{
                "joint_" + k: record[k]
                for k in (
                    "mean_variance",
                    "effective_rank",
                    "within_orbit_fraction",
                    "leading_fraction",
                    "offdiag_corr_rms",
                    "collapsed",
                    "phase_blind",
                )
                if record
            },
        }
    require(not joint, "unpaired joint spectrum")


def build(outputs):
    stages = {s: [row for k in TITLES for row in contrasts(k, s)] for s in STAGES}
    for rows in stages.values():
        require(len(rows) == 72, "missing comparisons")
    costs = [resources(k, s) for k in (*TITLES, "order") for s in STAGES]
    totals = {
        k: sum((r[k] or 0) for r in costs)
        for k in costs[0]
        if k not in ("stage", "study", "peak_bytes")
    }
    totals["peak_bytes"] = max(r["peak_bytes"] for r in costs)
    totals["primary"] = {
        s: dict(Counter(r["verdict"] for r in rows)) for s, rows in stages.items()
    }
    with stage_directory(outputs) as tmp:
        table(tmp / "primary.csv", stages["pilot"] + stages["confirm"])
        publish_bytes(tmp / "primary.md", ("\n".join(contrast_table(stages)) + "\n").encode())
        table(tmp / "compute.csv", costs)
        table(tmp / "signals.csv", (r for s in STAGES for r in signal_profiles(s)))
        table(
            tmp / "budgets.csv",
            (
                row
                for k in (*TITLES, "order")
                if k != "height"
                for s in STAGES
                for row in budgets(k, s)
            ),
        )
        publish(tmp / "totals.json", totals)
    return totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    print(build(args.output))
