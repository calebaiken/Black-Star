"""Run a registered sequential CPU experiment, defaulting to a short integration test."""

import argparse
import tempfile
from contextlib import contextmanager
from pathlib import Path

from ..composition.design import STAGES
from ..composition.score import Locked, score
from ..composition.train import seal, sweep
from ..generalization.partition import sha
from ..geometry.records import publish, read, require_hash
from .design import STUDIES, Run, Study, check_disk
from .evidence import analyze


@contextmanager
def stage_directory(target):
    """Locks and compact summaries become visible only after successful completion."""
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp) / "record"
        yield folder
        folder.rename(target)


class Predictions:
    def __init__(self, run):
        self.module = run.study.module("_score")
        self.jobs_by_name = {}
        for name, seed in run.cells:
            for snapshot in self.module.snapshots(run.plan, run.stage, name):
                self.jobs_by_name[f"{name}-{seed}-{snapshot}"] = name, seed, snapshot
        for control in self.module.controls(run.plan):
            if not control.isidentifier() or control in self.jobs_by_name:
                raise ValueError("invalid control name")
            self.jobs_by_name[control] = control, 0, "last"

    def jobs(self, locked):
        return list(self.jobs_by_name)

    def infer(self, locked, data, job):
        name, seed, snapshot = self.jobs_by_name[job]
        model = locked.model(name, seed, snapshot) if seed else None
        return self.module.predict(locked.plan, name, model, data, locked.run.development)


def seal_fits(run, root, resume, exercise):
    training = root / "training"
    if not (resume and (training / "complete.json").exists()):
        sweep(run, training, resume=resume and training.exists(), interrupt=exercise)
    with stage_directory(root / "lock") as folder:
        lock = seal(run, training, folder)
        publish(
            folder / "disk.json",
            {
                "available_bytes": check_disk(root),
                "training_bytes": sum(
                    f.stat().st_size for f in training.rglob("*") if f.is_file()
                ),
            },
        )
    print("Sealed", lock["fits"], "fits,", lock["updates"], "updates", sha(lock), flush=True)


def evaluate(run, root, resume):
    locked = Locked(run, root / "training", root / "lock")
    predictions = Predictions(run)
    raw = root / "predictions"
    if not (resume and (raw / "complete.json").exists()):
        score(locked, raw, resume=resume and raw.exists(), module=predictions)
    with stage_directory(root / "review") as folder:
        folder.mkdir()
        analysis = analyze(locked, raw, folder, predictions.module, predictions.jobs_by_name)
    print("Scored", analysis["rows"], "rows", analysis["outputs_sha256"], flush=True)


def decision(study):
    """No automatic hyperparameter selection. Bind confirm to the first pilot record."""
    run = Run(study, "confirm")
    review = read(study.archive / "pilot/review/analysis.json")
    pilot = read(study.archive / "pilot/lock/lock.json")
    require_hash(pilot, review["lock_sha256"], "pilot lock")
    if pilot["run_sha256"] != Run(study, "pilot").digest:
        raise ValueError("wrong pilot")
    return {
        "pilot_sha256": sha(review),
        "design_sha256": sha(study.index),
        "confirmation_sha256": run.digest,
        "cells": run.schedule["cells"],
        "decision": "retain complete registered grid, last update",
    }


def stable(fits):
    """Retain histories, optimizer/RNG states and tensor values. Ignore restart and timing."""
    result = []
    for r in fits:
        stable_row = {
            k: v
            for k, v in r.items()
            if k
            not in {"fit_elapsed_s", "snapshot_cpu_s", "peak_bytes", "resumed", "checkpoints"}
        }
        stable_row["checkpoints"] = {
            key: [info["step"], info["weights_sha256"]]
            for key, info in r["checkpoints"].items()
        }
        result.append(stable_row)
    return result


def compare(archive, result):
    fits = read(result / "lock/training.json.gz")
    original = read(archive / "lock/training.json.gz")
    for root, records in ((archive, original), (result, fits)):
        lock = read(root / "lock/lock.json")
        require_hash(records, lock["training_sha256"], "training")
        require_hash(lock, read(root / "review/analysis.json")["lock_sha256"], "weights")
    if stable(fits) != stable(original):
        raise ValueError("training replay mismatch")
    a, b = [read(path / "review/analysis.json") for path in (archive, result)]
    for k in ("test_sha256", "outputs_sha256", "observations_sha256", "effects_sha256"):
        if a[k] != b[k]:
            raise ValueError(f"replay differs on {k}")
    return {
        "fits": len(fits),
        "steps": sum(r["settings"]["steps"] for r in fits),
        "restarted": sum(r["resumed"] for r in fits),
        "weights": sum(len(r["checkpoints"]) for r in fits),
        "predictions": len(read(result / "review/inference.json.gz")),
        "training_values_sha256": sha(stable(fits)),
        "analysis_sha256": sha(b),
        "first_analysis_sha256": sha(a),
    }


def execute(study, stage="smoke", action="run", *, resume=False, exercise=False, strict=False):
    if action == "register":
        return study.generate(registering=True)
    if (stage != "smoke" or action == "decide") and not (
        study.root / "design/index.json"
    ).exists():
        study.generate()
    if action == "decide":
        spec = decision(study)
        publish(study.root / "decision.json", spec)
        return spec
    if strict and (stage == "smoke" or action == "fit"):
        raise ValueError("strict comparison needs a published scientific stage")
    root = study.root / stage
    if stage == "confirm" and decision(study) != read(study.archive / "decision.json"):
        raise ValueError("missing or changed confirmation decision")
    run = Run(study, stage)
    if action in ("fit", "run") and not (resume and (root / "lock").exists()):
        seal_fits(run, root, resume, exercise)
    if action == "fit":
        return read(root / "lock/lock.json")
    if action != "audit" and not (resume and (root / "review").exists()):
        evaluate(run, root, resume)
    if strict:
        receipt = compare(study.archive / stage, root)
        path = root / "strict.json"
        if resume and path.exists():
            require_hash(read(path), sha(receipt), "strict replay")
        else:
            publish(path, receipt)
        return receipt
    return read(root / "review/analysis.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=(*STAGES, "both"), default="smoke")
    parser.add_argument(
        "--action",
        choices=("register", "fit", "grade", "decide", "run", "audit"),
        default="run",
    )
    parser.add_argument("--exercise-restart", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    study = Study(args.study, args.output / args.study)
    for stage in ["pilot", "confirm"] if args.stage == "both" else [args.stage]:
        record = execute(
            study,
            stage,
            args.action,
            resume=args.resume,
            exercise=args.exercise_restart,
            strict=args.strict,
        )
        print(study.name, stage, args.action, sha(record), flush=True)


if __name__ == "__main__":
    main()
