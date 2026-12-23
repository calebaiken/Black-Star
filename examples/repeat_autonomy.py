"""Authenticate a completed CPU replay against the first archive, without fitting.

The seal already restored every checkpoint and revalidated its last state.
This pass binds those tensor digests to the raw files, checks raw predictions
and scores, and compares validation curves, training histories, optimizer,
RNG, known controls, grouped contrasts, proof contents and every CSV.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path

from blackstar.autonomy.design import ARCHIVE, STUDIES, Study
from blackstar.autonomy.run import compare, stable
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish, read, require_hash
from blackstar.geometry.tasks import memory_check

from .review_autonomy import require


def unpacked_hash(path):
    """Records are gzip over canonical JSON. Stream large logs under a small memory bound."""
    checksum = hashlib.sha256()
    with gzip.open(path, "rb") as source:
        while buffer := source.read(1 << 18):
            checksum.update(buffer)
    return checksum.hexdigest()


def recheck_design(study):
    study.configuration()
    folder = study.root / "design"
    require(read(folder / "index.json") == study.index, "replayed design")
    for name, digest in study.index["records"].items():
        require(
            name.isidentifier() and unpacked_hash(folder / f"{name}.json.gz") == digest, name
        )
    return sha(study.index)


def training(first, local, *, uninterrupted=False):
    previous = []
    ledgers = []
    for path in [first, local]:
        ledger = read(path / "lock/lock.json")
        rows = read(path / "lock/training.json.gz")
        require_hash(rows, ledger["training_sha256"], "training lock")
        require_hash(read(path / "lock/controls.json"), ledger["controls_sha256"], "controls")
        previous.append(rows)
        ledgers.append(ledger)
    for field in ("run_sha256", "stage", "fits", "updates", "checkpoints", "controls_sha256"):
        require(ledgers[0][field] == ledgers[1][field], field)
    require(stable(previous[0]) == stable(previous[1]), "fit values")
    replayed = sum(r["resumed"] for r in previous[1])
    require(not uninterrupted or replayed == 0, "expected uninterrupted run")
    by_file = {}
    identical = 0
    for original, repeat in zip(*previous, strict=True):
        cell = f"{repeat['name']}-{repeat['seed']}"
        root = local / "training" / cell
        raw = read(root / "fit.json")
        if local.name == "order":
            # Course.audit copies this existing digest into the matched-practice column at seal.
            require("practice" not in raw, "unexpected pre-seal column")
            raw["practice"] = raw["extra"]["practice_sha256"]
        require(raw == repeat, "run metadata")
        for label, snapshot in repeat["checkpoints"].items():
            digest = file_sha(root / (label + ".pt"))
            require(digest == snapshot["file_sha256"], "checkpoint bytes")
            identical += digest == original["checkpoints"][label]["file_sha256"]
            by_file[f"{cell}/{label}"] = digest
    locked = ledgers[1]
    require(len(by_file) == locked["checkpoints"], "checkpoint count")
    return {
        "fits": locked["fits"],
        "updates": locked["updates"],
        "first_restarts": sum(r["resumed"] for r in previous[0]),
        "repeat_restarts": replayed,
        "training_values_sha256": sha(stable(previous[1])),
        "tensor_matches": len(by_file),
        "file_matches": identical,
        "replay_files_sha256": sha(by_file),
        "update_cpu_s": locked["update_cpu_s"],
        "peak_bytes": locked["peak_training_bytes"],
        "runtime": locked["runtime"],
    }


def observations(first, local):
    receipt = compare(first, local)
    require(read(local / "strict.json") == receipt, "strict replay not recorded")
    analysis = read(local / "review/analysis.json")
    raw = local / "predictions"
    plan = read(raw / "plan.json")
    require(analysis["lock_sha256"] == plan["lock_sha256"], "inference weights")
    require(plan["test_sha256"] == analysis["test_sha256"], "inference split")
    records = read(raw / "complete.json")
    require(records == read(local / "review/inference.json.gz"), "prediction manifest")
    original = read(first / "review/inference.json.gz")
    require(set(records) == set(original) == set(plan["jobs"]), "prediction coverage")
    for key, record in records.items():
        require(key == record["job"] and record["plan_sha256"] == sha(plan), "job plan")
        require(record["outputs_sha256"] == original[key]["outputs_sha256"], "output digest")
        path = raw / (key + ".json.gz")
        require(file_sha(path) == record["file_sha256"], "prediction bytes")
        saved = read(path)
        require({**saved["record"], "file_sha256": file_sha(path)} == record, "raw record")
        require_hash(saved["outputs"], record["outputs_sha256"], "output values")
        del saved
        memory_check()
    require(
        unpacked_hash(raw / "observations.json.gz") == analysis["observations_sha256"], "scores"
    )
    require(
        analysis["diagnostics"] == read(first / "review/analysis.json")["diagnostics"], "extras"
    )
    return {
        "prediction_matches": len(records),
        "outputs_sha256": analysis["outputs_sha256"],
        "observations_sha256": analysis["observations_sha256"],
        "strict": receipt,
        "inference_cpu_s": analysis["inference_cpu_s"],
        "analysis_cpu_s": analysis["analysis_cpu_s"],
        "peak_bytes": max(analysis["peak_inference_bytes"], analysis["peak_analysis_bytes"]),
    }


def study_stage(first, local, *, course=False, uninterrupted=False):
    info = training(first, local, uninterrupted=uninterrupted)
    if course:
        require(
            read(first / "review/summary.json") == read(local / "review/summary.json"), "order"
        )
    else:
        forecast = observations(first, local)
        forecast["peak_bytes"] = max(forecast["peak_bytes"], info["peak_bytes"])
        info.update(forecast)
    files = {}
    for f in sorted((first / "review").iterdir()):
        if f.name in {"analysis.json", "inference.json.gz"}:
            continue
        path = local / "review" / f.name
        if f.suffix == ".gz":
            require(unpacked_hash(f) == unpacked_hash(path), f.name)
            files[f.name] = unpacked_hash(path)
        else:
            # Compare CSV values independently of Git or OS newline conventions.
            require(f.read_text(encoding="utf8") == path.read_text(encoding="utf8"), f.name)
            files[f.name] = sha(path.read_text(encoding="utf8"))
    info.update(reports=files, effects=len(read(local / "review/effects.json.gz")))
    return info


def review(root, studies=STUDIES, *, uninterrupted=False):
    results = {}
    designs = {}
    for name in studies:
        study = Study(name, root / name)
        designs[name] = recheck_design(study)
        for stage in ("pilot", "confirm"):
            first = ARCHIVE / name / stage
            local = root / name / stage
            require(local.resolve() != first.resolve(), "use a fresh repeated run")
            for course in (False, True) if name == "programs" else (False,):
                key = f"{'order' if course else name}/{stage}"
                opts = "order" if course else "."
                data = study_stage(
                    first / opts, local / opts, course=course, uninterrupted=uninterrupted
                )
                results[key] = data
                print(key, data["fits"], "fits", data["tensor_matches"], "weights", flush=True)
    summary = {
        field: sum(row.get(field, 0) for row in results.values())
        for field in (
            "fits",
            "updates",
            "first_restarts",
            "repeat_restarts",
            "tensor_matches",
            "file_matches",
            "prediction_matches",
            "effects",
            "update_cpu_s",
            "inference_cpu_s",
            "analysis_cpu_s",
        )
    }
    summary["peak_bytes"] = max(row["peak_bytes"] for row in results.values())
    summary["tables"] = sum(
        path.endswith(".csv") for row in results.values() for path in row["reports"]
    )
    return {"results": results, "summary": summary, "designs": designs}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--study", choices=STUDIES)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--uninterrupted", action="store_true")
    args = cli.parse_args()
    result = review(
        args.root, [args.study] if args.study else STUDIES, uninterrupted=args.uninterrupted
    )
    if args.output:
        publish(args.output, result)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
