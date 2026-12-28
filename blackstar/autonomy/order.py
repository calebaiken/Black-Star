"""Gate the order comparison on pilot validation learning. Never open inference/test rows."""

import argparse
import random
import statistics
from pathlib import Path

import torch

from ..composition.score import Locked
from ..composition.train import seal, sweep
from ..generalization.partition import sha
from ..geometry.records import publish, read, require_hash
from . import pointers, programs
from .design import Run, Study, matched
from .evidence import collapse, report
from .run import decision, stable, stage_directory

ARMS = ("pointer", "strict", "replay")


def gate(study):
    pilot = study.archive / "pilot/lock"
    records = read(pilot / "training.json.gz")
    lock = read(pilot / "lock.json")
    require_hash(records, lock["training_sha256"], "pilot fits")
    if Run(study, "pilot").digest != lock["run_sha256"]:
        raise ValueError("wrong pilot lock")
    values = {
        str(r["seed"]): r["curve"][-1][1]["joint"] for r in records if r["name"] == "pointer"
    }
    if set(values) != set(map(str, study.configuration()["stages"]["pilot"]["seeds"])):
        raise ValueError("incomplete gate")
    return {
        "pilot_training_sha256": sha(records),
        "pilot_validation": values,
        "proceed": statistics.fmean(values.values()) > 0.10,
    }


class Course:
    task = programs.ProgramTask
    build = staticmethod(programs.build)

    @staticmethod
    def fixed(development):
        return {"selection": "pilot validation only", "scope": "development only"}

    @staticmethod
    def audit(stage, records, plan):
        matched(
            records,
            ARMS,
            [
                "initial_sha256",
                "labels",
                "settings",
                "exposure_sha256",
                "batch_multiset_sha256",
            ],
        )
        for r in records:
            if r["extra"]["joint_rows"]:
                raise ValueError("order study requires zero joint exposures")
            r["practice"] = r["extra"]["practice_sha256"]
        matched(records, ARMS, ["practice"])


class OrderRun(Run):
    def __init__(self, study, stage):
        super().__init__(study, stage)
        self.adapter = Course
        self.cells = [
            (n, seed)
            for seed in self.plan["stages"][stage]["seeds"]
            for n in random.Random(f"order-{seed}").sample(ARMS, len(ARMS))
        ]
        self.schedule.update(order=True, cells=[list(c) for c in self.cells])
        self.digest = sha(self.schedule)


@torch.no_grad()
def observe(locked, reference):
    """Score each fresh validation shape separately. Confirm the mixed reference fit."""
    run = locked.run
    rows = run.development["validation"]
    features, labels = programs._batch(rows, False, False)
    base = {r["seed"]: r for r in reference if r["name"] == "pointer"}
    for (arm, seed), record in locked.fits.items():
        # The time series metadata binds a different run. Model tensors must still match.
        if arm == "pointer":
            for key in ("best", "last"):
                if (
                    record["checkpoints"][key]["weights_sha256"]
                    != base[seed]["checkpoints"][key]["weights_sha256"]
                ):
                    raise ValueError("interleaved replay disagrees")
        results = {
            tag: pointers.accuracy(locked.model(arm, seed, tag)(*features), labels)
            for tag in ("before", "last")
        }
        for i, row in enumerate(rows):
            before, last = (int(x[i]) for x in results.values())
            yield {
                "panel": row["tier"],
                "group": row["shape"],
                "arm": arm,
                "seed": seed,
                "metrics": {
                    "before": before,
                    "last": last,
                    "gain": last - before,
                    "lost": before * (1 - last),
                    "recovered": (1 - before) * last,
                },
            }


def run_order(study, stage, *, resume=False, exercise=False, strict=False):
    proceed = gate(study)
    if not proceed["proceed"]:
        return proceed
    if stage == "confirm" and decision(study) != read(study.archive / "decision.json"):
        raise ValueError("wrong confirmation plan")
    run = OrderRun(study, stage)
    root, archive = study.root / stage / "order", study.archive / stage / "order"
    training = root / "training"
    if not (resume and (root / "lock").exists()):
        if not (resume and (training / "complete.json").exists()):
            sweep(run, training, resume=resume and training.exists(), interrupt=exercise)
        with stage_directory(root / "lock") as folder:
            seal(run, training, folder)
    locked = Locked(run, training, root / "lock")
    if not (resume and (root / "review").exists()):
        source = study.archive / stage / "lock"
        ref = read(source / "training.json.gz")
        require_hash(ref, read(source / "lock.json")["training_sha256"], "interleaved fits")
        observations = list(observe(locked, ref))
        comparisons = [
            (tier, arm, "pointer", metric, metric != "lost", "development")
            for tier in run.plan["tiers"]
            for arm in ARMS[1:]
            for metric in ("before", "last", "gain", "lost", "recovered")
        ]
        with stage_directory(root / "review") as output:
            output.mkdir()
            summary = report(output, collapse(observations), run.plan, stage, comparisons)
            publish(output / "validation.json.gz", observations)
            publish(
                output / "summary.json",
                {
                    "observations_sha256": sha(observations),
                    "gate": proceed,
                    "training_values_sha256": sha(stable(list(locked.fits.values()))),
                    **summary,
                },
            )
    record = read(root / "review/summary.json")
    if strict and record != read(archive / "review/summary.json"):
        raise ValueError("order study mismatch")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", choices=("pilot", "confirm"), required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exercise-restart", action="store_true")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    print(
        run_order(
            Study("programs", args.output / "programs"),
            args.stage,
            resume=args.resume,
            exercise=args.exercise_restart,
            strict=args.strict,
        )
    )
