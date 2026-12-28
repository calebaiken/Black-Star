"""Run the separate occurrence follow-up using the parent design, CPU loop and audit."""

import argparse
from pathlib import Path

from blackstar.autonomy.run import execute
from blackstar.autonomy.sites import Sites
from blackstar.generalization.partition import sha


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "work", type=Path, help="Working directory with the original frozen groups"
    )
    cli.add_argument("--stage", choices=("smoke", "pilot", "confirm", "both"), default="smoke")
    cli.add_argument(
        "--action",
        choices=("register", "fit", "grade", "decide", "run", "audit"),
        default="run",
    )
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--exercise-restart", action="store_true")
    cli.add_argument("--strict", action="store_true")
    args = cli.parse_args()
    if args.stage == "both" and args.action in ("register", "decide"):
        cli.error("registration and decision each apply once")
    study = Sites("sites", args.work / "sites")
    for stage in ["pilot", "confirm"] if args.stage == "both" else [args.stage]:
        print(
            stage,
            args.action,
            sha(
                execute(
                    study,
                    stage,
                    args.action,
                    resume=args.resume,
                    exercise=args.exercise_restart,
                    strict=args.strict,
                )
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
