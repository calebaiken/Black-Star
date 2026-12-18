"""Compare fresh same-code repeats with the first transfer and physics measurements."""

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

from blackstar.generalization.partition import sha, write

RECORDS = (
    "training",
    "scores",
    "comparisons",
    "followup",
    "guidance",
    "guidance_comparisons",
    "gradient_cosines",
    "operators",
    "pinn",
    "numerical",
    "pilots",
)
ARTIFACT_KEYS = {"file_sha256", "checkpoint_sha256"}
# These are wall timings and their statistical summaries only. Physical times remain.
TIMINGS = {
    "seconds",
    "fit_seconds",
    "rollout_seconds",
    "grading_seconds",
    "decoding_seconds",
    "modular_seconds",
    "waveform_seconds",
    "lifetime_seconds",
    "orbit_seconds",
}


def read(root, name):
    if name == "gradient_cosines":
        with gzip.open(root / (name + ".json.gz"), "rt") as f:
            return json.load(f)
    return json.loads((root / (name + ".json")).read_text())


def separate(data):
    artifacts, weights, predictions = {}, {}, {}

    def visit(node, path):
        if isinstance(node, list):
            return [visit(v, (*path, i)) for i, v in enumerate(node)]
        if isinstance(node, dict):
            result = {}
            for k, v in node.items():
                location = (*path, k)
                if k in ARTIFACT_KEYS:
                    artifacts[location] = v
                    continue
                if k in TIMINGS:
                    continue
                if k == "weights_sha256":
                    weights[location] = v
                if k in ("prediction_sha256", "predictions_sha256"):
                    predictions[location] = v
                result[k] = visit(v, location)
            return result
        return node

    return visit(data, ()), artifacts, weights, predictions


def compare(original, repeat):
    a, files_a, w_a, p_a = separate(original)
    b, files_b, w_b, p_b = separate(repeat)

    def counts(x, y):
        return {
            "total": len(x.keys() | y.keys()),
            "identical": sum(x[k] == y[k] for k in x.keys() & y.keys()),
        }

    return {
        "original_sha256": sha(a),
        "repeat_sha256": sha(b),
        "equal": sha(a) == sha(b),
        "checkpoint_files": counts(files_a, files_b),
        "model_weights": counts(w_a, w_b),
        "prediction_hashes": counts(p_a, p_b),
    }


def audit(replica, published=Path("results/v05")):
    results = {name: compare(read(published, name), read(replica, name)) for name in RECORDS}
    totals = {}
    for key in ("model_weights", "checkpoint_files", "prediction_hashes"):
        totals[key] = dict(sum((Counter(r[key]) for r in results.values()), Counter()))
    return {
        "scope": "Same code and seeds in new directories. Matching results do not establish independent reproduction.",
        "ignored_timing_keys": sorted(TIMINGS),
        "separate_serialization_keys": sorted(ARTIFACT_KEYS),
        "records": results,
        "totals": totals,
        "matched": sum(r["equal"] for r in results.values()),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    result = audit(args.records)
    write(args.output, result)
    print(json.dumps(result["totals"], indent=2))
    for name, item in result["records"].items():
        print(name, item["equal"])
    if result["matched"] != len(RECORDS):
        raise SystemExit("at least one scientific record differs")
