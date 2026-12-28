"""Serial local CPU entry point. Use a fresh run directory per configuration."""

import argparse
import os
import platform
import sys
from pathlib import Path
from time import perf_counter, process_time

for key in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import torch

from ..discovery.storage import writer
from ..geometry.records import publish
from .evaluation import run
from .experiment import PROFILES, diagnose, rss


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=(
            "diagnose",
            "fit",
            "evaluate",
            "confirm",
            "report",
            "replay",
            "conjecture",
            "all",
        ),
    )
    p.add_argument("root", type=Path)
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--width", type=int, choices=(32, 64, 128), default=32)
    p.add_argument("--updates", type=int)
    p.add_argument("--stop", type=int, help="interrupt first fit after this step")
    p.add_argument(
        "--jepa", action="store_true", help="include optional clock training interventions"
    )
    args = p.parse_args()
    if args.stop is not None and args.action != "fit":
        p.error("--stop requires fit")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start, cpu = perf_counter(), process_time()
    root = args.root
    actions = (
        ("diagnose", "fit", "evaluate", "report") if args.action == "all" else (args.action,)
    )
    if args.action == "replay":
        from .reporting import replay

        replay(root)
        return
    with writer(root):
        for action in actions:
            if action == "diagnose":
                diagnose(root, args.profile)
            elif action == "report":
                from .reporting import report

                report(root)
            elif action == "conjecture":
                from .conjecture import study

                study(root, args.profile)
            else:
                run(
                    root,
                    args.profile,
                    action,
                    width=args.width,
                    updates=args.updates,
                    auxiliary=args.jepa,
                    stop=args.stop,
                )
                if action == "confirm":
                    diagnose(root, args.profile, True)
        path = root / f"{args.action}-{'partial' if args.stop else 'complete'}.json"
        if not path.exists():
            publish(
                path,
                {
                    "cpu": process_time() - cpu,
                    "elapsed": perf_counter() - start,
                    "rss": rss(),
                    "platform": platform.platform(),
                    "python": sys.version,
                    "torch": torch.__version__,
                    "args": sys.argv[1:],
                },
            )


if __name__ == "__main__":
    main()
