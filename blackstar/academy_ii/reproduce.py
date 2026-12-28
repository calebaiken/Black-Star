"""Verify the compact evidence bundle and compare a new same-code repeat by content."""

import argparse
from pathlib import Path

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from .config import RECORDS, read, settings
from .evaluate import filenames, methods_and_seeds
from .lock import load_lock
from .report import unpack

FILES = {"scores.json.gz", "estimates.json.gz", "metrics.csv", "comparisons.csv"}


def inspect(root):
    """No weights, blind questions or predictions are required for this check."""
    root = Path(root)
    lock = load_lock(root / "training.json")
    folder = root / "evaluation"
    evaluation = read(folder / "evaluation.json")
    if (
        sha(lock) != evaluation["lock_sha256"]
        or sha(read(RECORDS / "dataset.json")) != evaluation["dataset_sha256"]
        or set(evaluation["files"]) != FILES
        or any(file_sha(folder / k) != v for k, v in evaluation["files"].items())
        or set(evaluation["predictions"]) != {"public", "blind"}
        or any(set(v) != filenames(settings()) for v in evaluation["predictions"].values())
    ):
        raise ValueError("commitments do not match this study")
    scores = unpack(folder / "scores.json.gz")
    estimates = unpack(folder / "estimates.json.gz")
    methods = methods_and_seeds(settings())
    if (
        set(scores) != set(methods)
        or any(set(scores[k]) != set(map(str, v)) for k, v in methods.items())
        or sha(scores) != evaluation["scores_sha256"]
        or sha(estimates) != evaluation["estimates_sha256"]
    ):
        raise ValueError("unmatched measurement records")
    return lock, evaluation


def _compare(mapping1, mapping2):
    if set(mapping1) != set(mapping2):
        raise ValueError("different comparison sets")
    changed = sorted(k for k, v in mapping1.items() if v != mapping2[k])
    return {"n": len(mapping1), "identical": len(mapping1) - len(changed), "changed": changed}


def compare(reference, repeat):
    """A match is a same-code reproducibility check, independent of time and memory."""
    original, first = inspect(reference)
    copied, second = inspect(repeat)
    if Path(reference).resolve() == Path(repeat).resolve():
        raise ValueError("use a fresh directory")
    if first["blind_commitment"] != second["blind_commitment"]:
        raise ValueError("different blind samples")

    def fits(field):
        return _compare(
            {k: field(e) for k, e in original["fits"].items()},
            {k: field(e) for k, e in copied["fits"].items()},
        )

    return {
        "original_lock_sha256": sha(original),
        "repeat_lock_sha256": sha(copied),
        "control_weights": _compare(original["control_weights"], copied["control_weights"]),
        "initial_weights": fits(lambda e: e["meta"]["task"]["initial_sha256"]),
        "exposure": fits(lambda e: e["exposure_sha256"]),
        "histories": fits(lambda e: e["history_sha256"]),
        **{
            f"{label}_{kind}": fits(lambda e, l=label, k=kind: e["checkpoints"][l][k])
            for label in ("best", "last")
            for kind in ("weights_sha256", "file_sha256")
        },
        **{
            kind: _compare(first["predictions"][kind], second["predictions"][kind])
            for kind in ("public", "blind")
        },
        "same_scores": first["scores_sha256"] == second["scores_sha256"],
        "same_estimates": first["estimates_sha256"] == second["estimates_sha256"],
        "repeat_sweep": copied["sweep"],
        "repeat_training_seconds": copied["training_seconds"],
        "repeat_max_peak_process_bytes": copied["max_peak_process_bytes"],
        "repeat_inference_seconds": second["elapsed_seconds"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=RECORDS)
    parser.add_argument("--repeat", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeat:
        result = compare(args.reference, args.repeat)
        print(result)
        if args.output:
            write(args.output, result)
    else:
        if args.output:
            parser.error("--output requires --repeat")
        locked, meta = inspect(args.reference)
        print("Training lock", sha(locked))
        print("Score digest", meta["scores_sha256"])
