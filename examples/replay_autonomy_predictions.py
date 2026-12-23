"""Predict from compact verified weights, without loading checkpoints, grades or test labels."""

import argparse
import time
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import torch

from blackstar.autonomy import height_score, portable
from blackstar.autonomy.design import ARCHIVE, STUDIES, Run, Study
from blackstar.autonomy.run import Predictions
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.geometry.records import locked, publish, read, require_hash
from blackstar.geometry.tasks import memory_check


def forecasts(reader, root, name, stage):
    study = Study(name, root / name)
    run = Run(study, stage)
    tests = study.data(stage, "test")
    grid = Predictions(run)

    def model(arm, seed, snapshot):
        if snapshot != "last":
            raise ValueError("inference pack contains only final weights")
        return reader.model(name, stage, arm, seed)

    adapter = SimpleNamespace(plan=run.plan, run=run, model=model)
    for job in grid.jobs(adapter):
        yield job, grid.infer(adapter, tests, job)


def extrapolate(reader, root, stage):
    folder = root / "height/design"
    plan = read(height_score.CONFIG)
    index = read(ARCHIVE / "height/design/index.json")
    require_hash(plan, index["config_sha256"], "height configuration")
    require_hash(read(folder / "index.json"), sha(index), "height data")
    tests = list(chain.from_iterable(locked(stage + "_test", folder)))
    for job, (name, seed, schedule) in height_score.jobs(plan, stage).items():
        model = reader.model("reach", stage, name.split("_")[0], seed) if seed else None
        if schedule == "extended":
            model.rounds = plan["synchronous"]
        yield job, height_score.answer(model, tests, plan["batch"], schedule == "sweep")


def compare(reader, root, name, stage):
    start = time.process_time()
    folder = ARCHIVE / name / stage
    if name == "height":
        jobs = extrapolate(reader, root, stage)
    else:
        folder = folder / "review"
        jobs = forecasts(reader, root, name, stage)
    expected = read(folder / "inference.json.gz")
    output = {}
    for job, values in jobs:
        if job in output or sha(values) != expected[job]["outputs_sha256"]:
            raise ValueError(f"prediction mismatch: {name} {stage} {job}")
        output[job] = expected[job]["outputs_sha256"]
        del values
        memory_check()
    require_hash(output, read(folder / "analysis.json")["outputs_sha256"], "all predictions")
    return {
        "matched": len(output),
        "outputs_sha256": sha(output),
        "cpu_s": time.process_time() - start,
        "peak_bytes": memory_check(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    studies = (*STUDIES, "height")
    cli.add_argument("archive", type=Path)
    cli.add_argument("work", type=Path, help="unpacked groups, or the full experiment root")
    cli.add_argument("--output", type=Path)
    cli.add_argument("--study", choices=studies)
    cli.add_argument("--stage", choices=portable.STAGES)
    args = cli.parse_args()
    torch.set_num_threads(1)
    runs = {}
    with portable.Weights(args.archive) as bundle:
        for name in [args.study] if args.study else studies:
            for stage in [args.stage] if args.stage else portable.STAGES:
                key = f"{name}/{stage}"
                runs[key] = compare(bundle, args.work, name, stage)
                print(key, runs[key]["matched"], "matched", flush=True)
    if args.output:
        publish(
            args.output,
            {
                "weights_zip_sha256": file_sha(args.archive),
                "panels": runs,
                "matched": sum(row["matched"] for row in runs.values()),
            },
        )


if __name__ == "__main__":
    main()
