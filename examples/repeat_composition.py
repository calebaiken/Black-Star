"""Compare two sealed studies, without loading checkpoints or training a model."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

RESULTS = Path("results/composition")


def read(path):
    with (gzip.open if path.suffix == ".gz" else open)(path, "rb") as f:
        return json.load(f)


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def load(root):
    lock = read(root / "lock.json")
    fits = read(root / "training.json.gz")
    require(digest(fits) == lock["training_sha256"], "changed training table")
    require(digest(read(root / "controls.json")) == lock["controls_sha256"], "bad controls")
    report = read(root / "evaluation/analysis.json")
    require(report["lock_sha256"] == digest(lock), "different training lock")
    outputs = read(root / "evaluation/inference.json")
    ids = {k: row["outputs_sha256"] for k, row in outputs.items()}
    require(digest(ids) == report["outputs_sha256"], "changed prediction digests")
    return lock, fits, report


def fixed(record):
    varying = {"resumed", "fit_elapsed_s", "snapshot_cpu_s", "peak_bytes", "checkpoints"}
    return {k: v for k, v in record.items() if k not in varying}


def compare(original, repeat):
    lock, fits, analysis = load(original)
    other, new, result = load(repeat)
    for k in ("run_sha256", "controls_sha256", "stage", "fits", "checkpoints", "updates"):
        require(lock[k] == other[k], f"different {k}")
    require(lock["fits"] == len(fits), "wrong number of fits")
    resumed = tensors = identical = 0
    for f, g in zip(fits, new, strict=True):
        key = f["name"], f["seed"]
        require(fixed(f) == fixed(g), f"different fit {key}")
        resumed += int(g["resumed"])
        require(f["checkpoints"].keys() == g["checkpoints"].keys(), f"different stages {key}")
        for label, checkpoint in f["checkpoints"].items():
            c = g["checkpoints"][label]
            require(c["step"] == checkpoint["step"], f"different step {key} {label}")
            require(
                c["weights_sha256"] == checkpoint["weights_sha256"], f"weights {key} {label}"
            )
            tensors += 1
            identical += c["file_sha256"] == checkpoint["file_sha256"]
    require(tensors == lock["checkpoints"], "wrong checkpoint count")
    skip = {
        "analysis_cpu_s",
        "lock_sha256",
        "peak_analysis_bytes",
        "inference_cpu_s",
        "peak_inference_bytes",
    }
    require(analysis.keys() == result.keys(), "unexpected analysis fields")
    for k in analysis.keys() - skip:
        require(analysis[k] == result[k], f"different {k}")
    # Job timings, CPU budgets and high-water marks vary. Check all scientific tables.
    tables = {}
    ignore = {"analysis.json", "inference.json", "budgets.csv", "budget_means.csv"}
    for path in sorted((original / "evaluation").iterdir()):
        if path.name in ignore:
            continue
        copy = repeat / "evaluation" / path.name
        require(path.read_bytes() == copy.read_bytes(), f"changed table {path.name}")
        tables[path.name] = hashlib.sha256(copy.read_bytes()).hexdigest()
    return {
        "run_sha256": lock["run_sha256"],
        "first_lock_sha256": digest(lock),
        "repeat_lock_sha256": digest(other),
        "repeat_training_sha256": other["training_sha256"],
        "identical_fits_excluding_resources_resume_and_file_encoding": len(fits),
        "restarted_fits": resumed,
        "updates": lock["updates"],
        "identical_weight_digests": tensors,
        "identical_checkpoint_files": identical,
        "identical_output_sha256": result["outputs_sha256"],
        "identical_tables": tables,
        "repeat_update_cpu_s": other["update_cpu_s"],
        "repeat_inference_cpu_s": result["inference_cpu_s"],
        "repeat_peak_bytes": max(
            other["peak_training_bytes"],
            other["audit_peak_bytes"],
            result["peak_inference_bytes"],
            result["peak_analysis_bytes"],
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "study", choices=("algebra", "physics", "proof", "locality", "restoring")
    )
    parser.add_argument("sealed", type=Path, help="directory containing replay stage locks")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = {
        stage: compare(RESULTS / args.study / stage, args.sealed / stage)
        for stage in ("pilot", "confirm")
    }
    body = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
    if args.out:
        with args.out.open("x", encoding="utf-8", newline="\n") as f:
            print(body, file=f)
    print(body)


if __name__ == "__main__":
    main()
