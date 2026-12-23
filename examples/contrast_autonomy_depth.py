"""Post-fit routes diagnostic. Keep weights, goals and ordering fixed and relax both ceilings."""

import argparse
import time
from pathlib import Path

from blackstar.autonomy import routes_score, search_score
from blackstar.autonomy.evidence import collapse, report
from blackstar.autonomy.frozen import restored
from blackstar.composition.analysis import summarize, table
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish, read, require_hash
from blackstar.geometry.tasks import memory_check
from examples.repeat_composition import require

BUDGET = {"nodes": 23, "calls": 24}
CONTROLS = ("edit", "beam_edit", "bag", "beam_bag")
ARMS = (*CONTROLS, "rank", "beam_rank", "value", "beam_value")


def comparisons():
    pairs = [(a + "24", a) for a in ARMS]
    pairs.extend(("beam_" + x + "24", x + "24") for x in ("edit", "bag", "value", "rank"))
    for panel in routes_score.PANELS:
        for a, b in pairs:
            for metric in ("success", "calls", "nodes"):
                yield panel, a, b, metric, metric == "success", "exploratory"


def infer(locked, path):
    x = locked.test_data()
    plan = {**locked.plan, "budget": BUDGET}
    ledger, timing = {}, {}
    for name, seed in [*locked.fits, *[(k, 0) for k in CONTROLS]]:
        job = f"{name}-{seed}"
        model = locked.model(name, seed) if seed else None
        before = time.process_time()
        response = routes_score.predict(plan, name, model, x, locked.run.development)
        timing[job] = time.process_time() - before
        memory_check()
        ledger[job] = sha(response)
        publish(path / (job + ".json.gz"), response)
        print(job, round(timing[job], 3), flush=True)
    index = {"budget": BUDGET, "inputs_sha256": sha(x), "predictions": ledger}
    publish(path / "predictions.json", index)
    publish(path / "cost.json", {"cpu_s": timing, "peak_bytes": memory_check()})
    return plan, x, index


def grade(locked, plan, x, index, path, review):
    stage = locked.stage
    study = locked.run.study
    ref = study.data(stage, "reference")
    original = read(study.root / stage / "predictions/observations.json.gz")
    published = read(study.archive / stage / "review/analysis.json")
    require_hash(original, published["observations_sha256"], "original scores")
    old = {
        (r["arm"], r["panel"], r["group"], r["seed"]): r["metrics"]
        for r in original
        if r["arm"] in ARMS and "proof" in r
    }
    motif = {
        (panel + "_cases", r["group"]): r["motif"] for panel, rows in ref.items() for r in rows
    }
    paired, records, detail = [], [], []
    for job, digest in index["predictions"].items():
        name, s = job.split("-")
        values = read(path / (job + ".json.gz"))
        require_hash(values, digest, "larger budget predictions")
        for row in routes_score.observe(plan, name, "last", x, ref, values, {}):
            if "proof" not in row:
                continue
            arm, key, p = row["arm"], row["group"], row["panel"]
            past = old.pop((arm, p, key, int(s)))
            current = row["metrics"]
            gains = {
                "recovered": current["success"] and not past["success"],
                "lost": past["success"] and not current["success"],
            }
            panel = p.removesuffix("_cases")
            location = {"panel": panel, "group": motif[p, key], "seed": int(s)}
            paired.extend(
                [
                    {**location, "arm": arm, "metrics": past},
                    {**location, "arm": arm + "24", "metrics": {**current, **gains}},
                ]
            )
            detail.append(
                {
                    "panel": panel,
                    "seed": int(s),
                    "arm": arm,
                    "length": current["witness_length"],
                    "short": past["success"],
                    "long": current["success"],
                    **gains,
                }
            )
            records.append({**row, "seed": int(s)})
    require(not old, "missing cases")
    stats = report(review, collapse(paired), plan, stage, comparisons())
    table(review / "lengths.csv", summarize(detail, ["panel", "length", "arm", "seed"]))
    info = search_score.diagnostics(records, review)
    replay = search_score.replay_proofs(review / "proofs.json.gz")
    require(info["unique_proofs"] == replay["verified_unique_proofs"], "missing recheck")
    audit = {
        **info,
        **stats,
        **replay,
        "predictions_sha256": sha(index),
        "original_sha256": published["observations_sha256"],
        "expanded_budget": BUDGET,
        "searches": len(records),
    }
    publish(review / "audit.json", audit)
    publish(review / "index.json", index)
    publish(review / "cost.json", read(path / "cost.json"))
    print(stage, audit, flush=True)


def audit(root, dest):
    dest.mkdir(parents=True, exist_ok=False)
    for stage in ("pilot", "confirm"):
        locked = restored(root, "routes", stage)
        path = dest / "raw" / stage
        review = dest / "results" / stage
        review.mkdir(parents=True)
        plan, x, index = infer(locked, path)
        grade(locked, plan, x, index, path, review)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    audit(args.root, args.output)
