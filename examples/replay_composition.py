"""Run registered CPU smoke cases or replay the original frozen experiments sequentially."""

import argparse
from pathlib import Path
from uuid import uuid4

from blackstar.composition.design import Study
from blackstar.composition.manifold import evaluate
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep
from blackstar.geometry.records import publish

from .repeat_composition import RESULTS, compare, digest, load, read, require
from .summarize_composition import STAGES, STUDIES


def staging(path):
    # Seal, manifold and analysis directories are small and write-once.
    # Keep a partial attempt for inspection if an interruption occurs.
    return path.with_name(f"{path.name}.part-{uuid4().hex[:8]}")


def resumable(path):
    if path.is_dir() and not (path / "plan.json").exists():
        # An interruption can happen before publication of the first plan.
        require(not any(path.iterdir()), f"directory without plan: {path}")
        path.rename(staging(path))
    return path.exists()


def train(run, root, exercise):
    fits, ledger = root / run.stage, root / "sealed" / run.stage
    if not (fits / "complete.json").exists():
        sweep(run, fits, interrupt=exercise, resume=resumable(fits))
    if not ledger.exists():
        pending = staging(ledger)
        seal(run, fits, pending)
        pending.rename(ledger)


def predict(run, root, strict):
    fits, ledger = root / run.stage, root / "sealed" / run.stage
    predictions = root / f"predictions-{run.stage}"
    locked = Locked(run, fits, ledger)
    if not (predictions / "complete.json").exists():
        score(locked, predictions, resume=resumable(predictions))
    output = ledger / "evaluation"
    if not output.exists():
        pending = staging(output)
        analyze(run, predictions, ledger, pending)
        pending.rename(output)
    _, _, report = load(ledger)
    require(report["test_sha256"] == digest(locked.test_data()), "wrong test set")
    require(
        read(predictions / "complete.json") == read(output / "inference.json"),
        "different prediction record",
    )
    if strict:
        return compare(run.study.root / run.stage, ledger)
    return {k: report[k] for k in ("outputs_sha256", "lock_sha256")}


def geodesics(root, stage, strict):
    target = root / "sealed" / stage
    if not target.exists():
        pending = staging(target)
        evaluate(stage, pending, archive=pending / "paths.json.gz")
        pending.rename(target)
    report = read(target / "analysis.json")
    require(digest(read(target / "paths.json.gz")) == report["paths_sha256"], "changed paths")
    require(report["within_limit"], "failed geodesic control")
    keys = ("paths_sha256", "score_sha256", "design_sha256", "primary")
    if strict:
        previous = read(RESULTS / "manifold" / stage / "analysis.json")
        require(all(report[k] == previous[k] for k in keys), "geodesic replay differs")
    return {k: report[k] for k in keys[:2]}


def replay(output, study=None, stage="smoke", *, resume=False, exercise=False, strict=False):
    if study is not None and study not in STUDIES:
        raise ValueError("unregistered study")
    if stage not in ("smoke", "both", *STAGES) or (strict and stage == "smoke"):
        raise ValueError("use strict comparison only for a published stage")
    stages = STAGES if stage == "both" else (stage,)
    studies = (study,) if study else STUDIES
    spec = {
        "stages": list(stages),
        "designs": {k: digest(read(RESULTS / k / "design/index.json")) for k in studies},
        "exercise_restart": exercise,
        "strict": strict,
    }
    if resume:
        require(not (output / "complete.json").exists(), "already complete")
        require(read(output / "plan.json") == spec, "incompatible replay")
    else:
        output.mkdir(parents=True, exist_ok=False)
        publish(output / "plan.json", spec)
    receipts = {}
    for k in studies:
        root = output / k
        if k == "manifold":
            receipts[k] = {s: geodesics(root, s, strict) for s in stages}
            continue
        for s in stages:
            print(f"Fitting {k} {s}", flush=True)
            train(Run(Study(k), s), root, exercise)
        # Seal both panels before touching that study's evaluation labels.
        receipts[k] = {}
        for s in stages:
            print(f"Evaluating {k} {s}", flush=True)
            receipts[k][s] = predict(Run(Study(k), s), root, strict)
    publish(output / "complete.json", receipts)
    return receipts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="new directory under runs/")
    parser.add_argument("--study", choices=STUDIES, help="default runs all studies")
    parser.add_argument("--stage", choices=("smoke", "both", *STAGES), default="smoke")
    parser.add_argument("--resume", action="store_true", help="continue an interrupted replay")
    parser.add_argument("--exercise-restart", action="store_true", help="restart first seed")
    parser.add_argument("--strict", action="store_true", help="compare to original full scores")
    args = parser.parse_args()
    replay(
        args.output,
        args.study,
        args.stage,
        resume=args.resume,
        exercise=args.exercise_restart,
        strict=args.strict,
    )
    print(f"Verified {args.output / 'complete.json'}")


if __name__ == "__main__":
    main()
