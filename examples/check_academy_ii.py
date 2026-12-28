"""Check released Academy II artifacts against Git before deserializing anything."""

import argparse
import json
from pathlib import Path

from .check_artifacts import compare


def files(records, private=False):
    def read(name):
        return json.loads((records / name).read_text(encoding="utf-8"))

    evidence = read("evaluation/evaluation.json")
    if private:
        frozen = read("blind_commitment.json")
        if frozen != evidence["blind_commitment"]:
            raise ValueError("sample differs from the frozen commitment")
        yield "holdout/blind.seed", frozen["seed_sha256"]
        yield "holdout/blind.jsonl", frozen["sha256"]
    else:
        for name, run in read("training.json")["fits"].items():
            for label in ("best", "last"):
                yield f"study/{name}/{label}.pt", run["checkpoints"][label]["file_sha256"]
    part = "blind" if private else "public"
    for name, digest in evidence["predictions"][part].items():
        yield f"predictions/{name}", digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--external", action="store_true", help="check the separate blind bundle"
    )
    args = parser.parse_args()
    if args.external and args.root.resolve().is_relative_to(Path.cwd().resolve()):
        parser.error("the external bundle must stay outside the checkout")
    result = compare(args.root, files(Path("results/academy_ii"), args.external))
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)
