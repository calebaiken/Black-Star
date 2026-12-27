"""Compare a completed local profile with the scientific receipts and measured Linux baseline."""

import argparse
import gzip
import json
import sqlite3
from pathlib import Path

from blackstar.geometry.records import publish, read


def compare(run, reference, out):
    plan = read(reference / "configuration.json")
    with sqlite3.connect(
        (run / "progress.sqlite").resolve().as_uri() + "?mode=ro", uri=True
    ) as db:
        current = json.loads(db.execute("SELECT v FROM records WHERE k='plan'").fetchone()[0])
        if plan["binding"] != current["binding"]:
            raise ValueError("configuration, manifest or scientific code differs")
        arch = {
            (r["domain"], r["arm"], r["seed"], r["step"]): r["weights"]
            for r in read(reference / "training_history.json.gz")
        }
        weight_matches = 0
        for (raw,) in db.execute("SELECT v FROM records WHERE k LIKE 'history/%'"):
            h = json.loads(raw)
            weight_matches += h["weights"] == arch.pop(
                (h["domain"], h["arm"], h["seed"], h["step"])
            )
        if arch:
            raise ValueError("missing training history")
        n = matches = 0
        with gzip.open(reference / "proposals.jsonl.gz", "rt") as f:
            for row in f:
                r = json.loads(row)
                record = db.execute(
                    "SELECT v FROM records WHERE k=?", (r["session"],)
                ).fetchone()
                if not record:
                    raise ValueError("incomplete benchmark")
                n += 1
                matches += json.loads(record[0])["events"] == r["events"]
        if db.execute("SELECT count(*) FROM records WHERE k LIKE 'trial/%'").fetchone()[0] != n:
            raise ValueError("unexpected benchmark sessions")
    profile = plan["config"]["profile"]
    runs = [read(p) for p in sorted(run.glob("resources-*.json"))]
    measured = [r for r in runs if r["command"][0] in (profile, "train", "benchmark")]
    if not measured:
        raise ValueError("missing resource receipt")
    first = next(r for r in read(reference / "resources.json") if r["command"][0] == profile)
    baseline = reference.parent / "linux_replay.json"
    base = (
        read(baseline)["measured"]
        if profile == "qualification" and baseline.is_file()
        else first
    )
    local = {
        k: op(r[k] for r in measured)
        for k, op in [
            ("elapsed_s", sum),
            ("sampled_cpu_s", sum),
            ("sampled_peak_process_mib", max),
            ("sampled_peak_tree_mib", max),
            ("sampled_peak_host_used_mib", max),
            ("host_total_mib", max),
        ]
    }
    result = {
        "profile": profile,
        "binding": plan["binding"],
        "platform": measured[-1]["platform"],
        "measurement_invocations": len(measured),
        "reference_measurement": "Linux replay" if base is not first else "first Linux profile",
        "measured": local,
        "local_minus_linux": {k: v - base[k] for k, v in local.items()},
        "training_segments": len(read(reference / "training_history.json.gz")),
        "matching_segment_tensors": weight_matches,
        "trial_sessions": n,
        "matching_ordered_proposal_and_verification_logs": matches,
    }
    publish(out, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    compare(a.run, a.reference, a.output)
