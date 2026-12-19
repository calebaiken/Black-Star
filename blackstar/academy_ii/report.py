"""Grade immutable prediction logs, aggregate families and estimate paired differences."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from . import VERSION
from .analysis import estimate
from .audit import DIAGNOSTICS
from .config import RECORDS, read, settings
from .evaluate import catalogue, eligible, external, filenames, methods_and_seeds, recover
from .lock import load_lock
from .metrics import grade, summarize


def score(samples, paths, files, cfg):
    rows = samples["public"] + samples["blind"]
    scores, indicators = {}, {}
    for method, seeds in methods_and_seeds(cfg).items():
        scores[method], indicators[method] = {}, []
        applicable = eligible(method, rows)
        for seed in seeds:
            filename = f"{method}-{seed}.jsonl"
            answers = []
            for kind in ("public", "blind"):
                answers.extend(
                    recover(
                        paths[kind] / filename,
                        files[kind][filename],
                        eligible(method, samples[kind]),
                    )
                )
            scores[method][str(seed)] = summarize(applicable, answers)
            correct = {r.id: grade(r, p).ok for r, p in zip(applicable, answers, strict=True)}
            # NaN denotes a family outside the declared scope of a derivative-only route.
            # Wrong, invalid, unsupported or missing outputs are always scored as zero.
            indicators[method].append([correct.get(r.id, float("nan")) for r in rows])
    return scores, indicators


def compress(path, data):
    payload = json.dumps(data, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    with path.open("xb") as f:
        f.write(gzip.compress(payload, mtime=0))


def unpack(path):
    return json.loads(gzip.decompress(Path(path).read_bytes()))


def tables(out, estimates, scores):
    """Convenient small tables. Unrounded per-family records remain in compressed JSON."""
    with (out / "comparisons.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(
            [
                "contrast",
                "endpoint",
                "metric",
                "seed7",
                "seed8",
                "seed9",
                "fixed",
                "mean",
                "sd",
                "p025",
                "p975",
            ]
        )
        for name, data in estimates["paired_differences"].items():
            for key, summary in data.items():
                if (
                    "/" in key
                    and not key.endswith("_drop/add")
                    and not key.endswith("_drop/linear")
                ):
                    continue
                metric = (
                    "both_correct"
                    if key in DIAGNOSTICS
                    else "drop"
                    if key.startswith("accuracy_drop")
                    else "family_macro"
                )
                values = summary["values"]
                cells = [*values, None] if len(values) == 3 else [None, None, None, values[0]]
                writer.writerow(
                    [
                        name,
                        key,
                        metric,
                        *cells,
                        summary["mean"],
                        summary["sd"],
                        *summary.get("group_interval", [None, None]),
                    ]
                )
    with (out / "metrics.csv").open("x", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        base = [
            "n",
            "groups",
            "distinct_targets",
            "exact",
            "verified",
            "invalid",
            "unterminated",
            "unsupported",
            "abstain",
            "mismatch",
            "prompt_accuracy",
            "group_accuracy",
            "target_accuracy",
            "all_correct_groups",
            "family_macro",
            "family_macro_exact",
        ]
        pairs = ["both_correct", "consistent", "both_gradable", "lost", "gained"]
        writer.writerow(["method", "seed", "split", *base, *pairs])
        for name, seeds in scores.items():
            for seed, data in seeds.items():
                for key, r in data.items():
                    writer.writerow(
                        [
                            name,
                            seed,
                            key,
                            *(r[k] for k in base),
                            *(r.get("paired", {}).get(k) for k in pairs),
                        ]
                    )


def report(lock_path, archive, public, blind, output, commitment_path):
    cfg = settings()
    locked = load_lock(lock_path)
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    paths = {"public": Path(public), "blind": external(blind)}
    meta = read(paths["public"] / "predictions.json")
    if (
        meta["version"] != VERSION
        or meta["lock_sha256"] != sha(locked)
        or meta["dataset_sha256"] != sha(read(RECORDS / "dataset.json"))
        or meta["blind_commitment"] != read(commitment_path)
        or set(meta["predictions"]) != set(paths)
        or any(set(v) != filenames(cfg) for v in meta["predictions"].values())
    ):
        raise ValueError("prediction manifest or training lock mismatch")
    samples, inventory = catalogue(archive, meta["blind_commitment"])
    if inventory != meta["inventory"]:
        raise ValueError("incorrect sample inventory")
    scores, indicators = score(samples, paths, meta["predictions"], cfg)
    estimates = estimate(samples["public"] + samples["blind"], indicators, scores, locked, cfg)
    output.mkdir(parents=True, exist_ok=False)
    compress(output / "scores.json.gz", scores)
    compress(output / "estimates.json.gz", estimates)
    tables(output, estimates, scores)
    write(
        output / "evaluation.json",
        {
            **meta,
            "scores_sha256": sha(scores),
            "estimates_sha256": sha(estimates),
            "files": {p.name: file_sha(p) for p in sorted(output.iterdir())},
        },
    )
    return scores, estimates


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("lock", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("public", type=Path)
    p.add_argument("blind", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--commitment", type=Path, default=RECORDS / "blind_commitment.json")
    args = p.parse_args()
    _, estimates = report(
        args.lock, args.archive, args.public, args.blind, args.output, args.commitment
    )
    print(
        "Small strict minus shuffle",
        estimates["paired_differences"]["small_strict - small_shuffle"]["parameter"],
    )
