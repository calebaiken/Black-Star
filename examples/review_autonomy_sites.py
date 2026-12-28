"""Audit the separate occurrence intervention and rebuild its small supplement."""

import argparse
import json
from pathlib import Path

from blackstar.autonomy.design import ARCHIVE
from blackstar.autonomy.run import stage_directory
from blackstar.autonomy.sites import Sites
from blackstar.composition.analysis import table
from blackstar.geometry.records import publish, read, require_hash

from . import repeat_autonomy, review_autonomy, summarize_autonomy

STAGES = ("pilot", "confirm")


def first(work=None):
    study = Sites("sites", (work or ARCHIVE) / "sites")
    if work:
        repeat_autonomy.recheck_design(study)
    plan = study.configuration()
    decision = read(study.archive / "decision.json")
    grid = review_autonomy.schedule(study, plan, "confirm")
    require_hash(grid, decision["confirmation_sha256"], "confirmation")
    review_autonomy.require(grid["cells"] == decision["cells"], "grid changed")
    require_hash(study.index, decision["design_sha256"], "prior data")
    require_hash(
        read(study.archive / "pilot/review/analysis.json"),
        decision["pilot_sha256"],
        "pilot",
    )
    return {stage: review_autonomy.detail(stage, study, plan, work, False) for stage in STAGES}


def replay(work):
    study = Sites("sites", work / "sites")
    repeat_autonomy.recheck_design(study)
    return {
        stage: repeat_autonomy.study_stage(study.archive / stage, study.root / stage)
        for stage in STAGES
    }


def export(path, summary):
    with stage_directory(path) as output:
        output.mkdir()
        publish(output / "first.json", summary)
        table(
            output / "compute.csv", (summarize_autonomy.resources("sites", s) for s in STAGES)
        )
        for name, callback in [
            ("primary", summarize_autonomy.contrasts),
            ("budgets", summarize_autonomy.budgets),
        ]:
            table(
                output / f"{name}.csv",
                (row for stage in STAGES for row in callback("sites", stage)),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--first", type=Path, help="verify raw original files in this work directory"
    )
    group.add_argument(
        "--replay", type=Path, help="verify a local rerun against the first record"
    )
    parser.add_argument(
        "--output", type=Path, help="new directory for published tables or a file for replay"
    )
    args = parser.parse_args()
    result = replay(args.replay) if args.replay else first(args.first)
    if args.output:
        if args.replay:
            publish(args.output, result)
        else:
            export(args.output, result)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
