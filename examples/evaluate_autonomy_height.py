"""Run the frozen depth extrapolation without training. Requires the earlier local designs."""

import argparse
from pathlib import Path

from blackstar.autonomy import height_score
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish

if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--stage", choices=("pilot", "confirm", "both"), default="both")
    cli.add_argument("--action", choices=("evaluate", "decide", "generate"), default="evaluate")
    cli.add_argument("--resume", action="store_true")
    cli.add_argument("--strict", action="store_true")
    args = cli.parse_args()
    if args.action == "decide":
        publish(args.root / "height/decision.json", height_score.decision())
    elif args.action == "generate":
        print("design", sha(height_score.register(args.root)))
    else:
        for stage in ("pilot", "confirm") if args.stage == "both" else (args.stage,):
            print(
                stage,
                height_score.evaluate(args.root, stage, resume=args.resume, strict=args.strict),
            )
