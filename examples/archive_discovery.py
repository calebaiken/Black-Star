"""Export immutable, compact research evidence from one durable discovery run."""

import argparse
import gzip
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from blackstar.conjecture.ir import identifier
from blackstar.discovery.data import validate
from blackstar.discovery.reporting import hit, report
from blackstar.geometry.records import publish, read


def archive(run, out):
    if not (run / "progress.sqlite").is_file():
        raise ValueError("missing run database")
    out.mkdir(parents=True, exist_ok=False)
    with sqlite3.connect(
        (run / "progress.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        plan = json.loads(db.execute("SELECT v FROM records WHERE k='plan'").fetchone()[0])
        manifest = read(run / "manifest.json")
        validate(manifest)
        if manifest["digest"] != plan["manifest"]:
            raise ValueError("wrong run manifest")
        publish(out / "configuration.json", plan)
        publish(out / "dataset.json.gz", manifest)
        publish(
            out / "splits.json.gz",
            [
                {k: r[k] for k in ("id", "domain", "split", "family", "ancestry", "target_id")}
                for r in manifest["examples"]
            ],
        )
        history = [
            json.loads(v)
            for (v,) in db.execute("SELECT v FROM records WHERE k LIKE 'history/%' ORDER BY k")
        ]
        publish(out / "training_history.json.gz", history)
        checkpoints = [
            {"checkpoint": k, "step": step, "sha256": sha, "bytes": size}
            for k, step, sha, size in db.execute(
                "SELECT k,step,digest,length(data) FROM states ORDER BY k"
            )
        ]
        publish(out / "checkpoints.json.gz", checkpoints)
        instances = []
        certificates = {}
        counterexamples = {}
        categories = Counter()
        with (
            (out / "proposals.jsonl.gz").open("xb") as raw,
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as log,
        ):
            for key, body in db.execute(
                "SELECT k,v FROM records WHERE k LIKE 'trial/%' ORDER BY k"
            ):
                r = json.loads(body)
                events = r.pop("events")
                log.write(
                    (
                        json.dumps({"session": key, "events": events}, separators=(",", ":"))
                        + "\n"
                    ).encode()
                )
                lengths = Counter()
                support_rank = None
                for i, (w, status, proof) in enumerate(events, 1):
                    categories[status] += 1
                    if w is not None:
                        lengths[len(w)] += 1
                        if support_rank is None and sorted(map(abs, w)) == sorted(
                            r["target_support"]
                        ):
                            support_rank = i
                    if proof:
                        receipt = {
                            "parent": r["id"],
                            "domain": r["domain"],
                            "signed_actions": w,
                            "status": status,
                            "evidence": proof,
                        }
                        (certificates if status == "verified" else counterexamples)[
                            identifier(receipt)
                        ] = receipt
                instances.append(
                    {
                        **r,
                        "session": key,
                        "support_rank": support_rank,
                        "proposal_lengths": lengths,
                    }
                )
        publish(out / "per_instance.json.gz", instances)
        publish(out / "certificates.json.gz", list(certificates.values()))
        publish(out / "counterexamples.json.gz", list(counterexamples.values()))
        publish(out / "verdict_counts.json", categories)
    summary = report(run)
    families = summary.pop("per_family_seed")
    publish(out / "per_family_seed.json.gz", families)
    publish(out / "statistics.json", summary)
    grouped = defaultdict(list)
    for r in instances:
        if r["domain"] == r["target_domain"] and r["stage"] == "final":
            grouped[r["domain"], r["arm"], r["seed"]].append(r)
    by_seed = [
        {
            "domain": d,
            "arm": a,
            "seed": s,
            "instances": len(rs),
            "hits16": sum(hit(r, 16) for r in rs),
            "hits_max": sum(hit(r, plan["config"]["candidate_budget"]) for r in rs),
            "median_first_rank_including_failures": median(
                r["first_rank"] or plan["config"]["candidate_budget"] + 1 for r in rs
            ),
            "generation_s": sum(r["generation_s"] for r in rs),
            "verification_cpu_s": sum(r["verification_cpu_s"] or 0 for r in rs),
            "verification_s": sum(r["verification_s"] for r in rs),
            "raw": sum(r["raw"] for r in rs),
        }
        for (d, a, s), rs in sorted(grouped.items())
    ]
    publish(out / "per_seed.json", by_seed)
    publish(
        out / "baselines.json",
        [r for r in by_seed if r["arm"] in ("exact", "uniform", "untrained")],
    )
    publish(out / "resources.json", [read(p) for p in sorted(run.glob("resources-*.json"))])
    print(
        f"Exported {len(instances)} sessions, {len(checkpoints)} checkpoints and {len(certificates)} distinct certificates."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    archive(a.run, a.output)
