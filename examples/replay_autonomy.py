"""One sequential command for the CPU smoke or the complete registered experiments."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from blackstar.autonomy.design import STUDIES


def commands(root, study=None, *, full=False, strict=False, resume=False, exercise=False):
    if not full and strict:
        raise ValueError("strict comparisons require the full scientific stages")
    options = []
    if strict:
        options.append("--strict")
    if resume:
        options.append("--resume")
    if exercise:
        options.append("--exercise-restart")
    for name in [study] if study else STUDIES:
        phase = "both" if full else "smoke"
        yield ["blackstar.autonomy.run", name, root, "--stage", phase, *options]
        if full and name == "programs":
            for stage in ("pilot", "confirm"):
                yield ["blackstar.autonomy.order", root, "--stage", stage, *options]
    if full and not study:
        yield [
            "examples.evaluate_autonomy_height",
            root,
            *[k for k in options if k != "--exercise-restart"],
        ]


def environment():
    return dict(
        os.environ,
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONHASHSEED="314159",
    )


def run(args):
    subprocess.run([sys.executable, "-m", *args], check=True, env=environment())


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("work", type=Path)
    cli.add_argument(
        "--full", action="store_true", help="both scientific stages, default smoke"
    )
    cli.add_argument("--study", choices=STUDIES)
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--exercise-restart", action="store_true")
    cli.add_argument("--strict", action="store_true")
    args = cli.parse_args()
    for cmd in commands(
        args.work,
        args.study,
        full=args.full,
        strict=args.strict,
        resume=args.resume,
        exercise=args.exercise_restart,
    ):
        run(cmd)


if __name__ == "__main__":
    main()
