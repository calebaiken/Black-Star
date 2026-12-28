"""CPU rehearsal or deterministic refit of registered studies, including interruptions."""

import argparse
import time
from pathlib import Path

from blackstar.composition.score import score
from blackstar.generalization.manifest import file_sha
from blackstar.geometry.records import publish
from blackstar.geometry.tasks import memory_check
from blackstar.jepa.design import STUDIES, Study
from blackstar.jepa.score import Locked, Scoring
from blackstar.jepa.training import Run

from .repeat_composition import digest, fixed, load, read, require
from .replay_composition import resumable, staging, train


def compare(previous, ledger):
    """Compare numerical artifacts. CPU prefixes come from the first pilot only."""
    lock, actual, report = load(ledger)
    first, expected, old = load(previous)
    require(first["run_sha256"] == lock["run_sha256"], "configuration or bank changed")
    require(len(actual) == len(expected) == lock["fits"] == first["fits"], "training coverage")
    byte = tensor = 0
    for a, b in zip(actual, expected, strict=True):
        require(fixed(a) == fixed(b), f"training trace mismatch {a['name']}/{a['seed']}")
        require(set(a["checkpoints"]) == set(b["checkpoints"]), "checkpoint roles")
        for tag, saved in a["checkpoints"].items():
            earlier = b["checkpoints"][tag]
            require(earlier["step"] == saved["step"], "step mismatch")
            require(earlier["weights_sha256"] == saved["weights_sha256"], "state mismatch")
            byte += int(earlier["file_sha256"] == saved["file_sha256"])
            tensor += 1
    require(first["checkpoints"] == lock["checkpoints"] == tensor, "checkpoint count")
    for key in (
        "stage",
        "study",
        "inputs_sha256",
        "reference_sha256",
        "outputs_sha256",
        "observation_sha256",
        "effects",
    ):
        require(report[key] == old[key], f"different {key}")
    if "selection" in report:
        for key in ("weights", "pilot_means", "config_sha256"):
            require(
                report["selection"][key] == old["selection"][key], "different pilot selection"
            )
    for file in ("per_seed.csv", "means.csv"):
        require(
            file_sha(ledger / "evaluation" / file) == file_sha(previous / "evaluation" / file),
            f"different {file}",
        )
    return {
        "weight_digests": tensor,
        "identical_files": byte,
        "predictions": len(read(ledger / "evaluation/inference.json")),
        "effects": len(report["effects"]),
    }


def validate_raw(raw, locked):
    plan = read(raw / "plan.json")
    manifest = read(raw / "complete.json")
    require(
        digest(locked.test_data()) == plan["test_sha256"]
        and locked.digest == plan["lock_sha256"],
        "prediction plan",
    )
    require(
        set(plan["jobs"]) == set(manifest) == set(Scoring(locked).registered), "job coverage"
    )
    for job, entry in manifest.items():
        path = raw / f"{job}.json.gz"
        require(entry["file_sha256"] == file_sha(path), f"prediction bytes changed {job}")
        require(
            entry["outputs_sha256"] == digest(read(path)["outputs"]), f"outputs changed {job}"
        )
    return manifest


def predict(run, root, strict):
    stage = run.stage
    raw = root / f"predictions-{stage}"
    ledger = root / "sealed" / stage
    locked = Locked(run, root / stage, ledger)
    method = Scoring(locked)
    if not (raw / "complete.json").exists():
        score(locked, raw, resume=resumable(raw), module=method)
    output = ledger / "evaluation"
    if not output.exists():
        pending = staging(output)
        method.analyze(raw, pending)
        pending.rename(output)
    manifest = validate_raw(raw, locked)
    lock, records, report = load(ledger)
    require(manifest == read(output / "inference.json"), "inference manifest")
    require(
        report["observation_sha256"] == digest(read(output / "observations.json.gz")),
        "changed scores",
    )
    return {
        "fits": len(records),
        "updates": lock["updates"],
        "interrupted_or_resumed": sum(r["resumed"] for r in records),
        "outputs_sha256": report["outputs_sha256"],
        "observation_sha256": report["observation_sha256"],
        **(compare(run.study.root / stage, ledger) if strict else {}),
    }


def replay(output, stage="smoke", study=None, *, exercise=False, resume=False, strict=False):
    if stage not in ("smoke", "pilot", "confirm", "both") or (strict and stage == "smoke"):
        raise ValueError("strict replay needs a published stage")
    studies = [Study(s) for s in ((study,) if study else STUDIES)]
    stages = ["pilot", "confirm"] if stage == "both" else [stage]
    plan = {
        "stages": stages,
        "studies": {s.name: digest(read(s.root / "design/index.json")) for s in studies},
        "exercise": exercise,
        "strict": strict,
    }
    if "confirm" in stages:
        plan["selections"] = {s.name: digest(read(s.root / "selection.json")) for s in studies}
    if resume:
        require(not (output / "complete.json").exists(), "already complete")
        require(plan == read(output / "plan.json"), "incompatible replay plan")
    else:
        output.mkdir(exist_ok=False, parents=True)
        publish(output / "plan.json", plan)
    records = {}
    started = time.perf_counter()
    for s in studies:
        for phase in stages:
            print("Replaying", s.name, phase, flush=True)
            run = Run(s, phase)
            root = output / s.name
            train(run, root, exercise)
            records[f"{s.name}/{phase}"] = predict(run, root, strict)
    receipt = {
        "studies": records,
        "strict": strict,
        "last_invocation_s": time.perf_counter() - started,
        "peak_bytes": memory_check(),
    }
    publish(output / "complete.json", receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--stage", choices=("smoke", "pilot", "confirm", "both"), default="smoke"
    )
    parser.add_argument("--study", choices=STUDIES)
    parser.add_argument("--exercise-restart", action="store_true")
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    print(
        replay(
            args.output,
            args.stage,
            args.study,
            exercise=args.exercise_restart,
            resume=args.resume,
            strict=args.strict,
        )
    )
