"""Run the fixed verifier on the post-study structural challenge."""

import argparse
import json
from pathlib import Path

from examples.adversaries import DEV_SEED, digest
from examples.adversaries import cases as primary
from examples.structural_claims import cases, freeze
from examples.verify_study import score, verdict

ROOT = Path("results/v04")


def evaluate(seed):
    commitment = json.loads((ROOT / "structural_freeze.json").read_text())
    if freeze(seed) != commitment:
        raise ValueError("expected the committed structural challenge")
    old = {
        digest(row.claim)
        for split, key in [(False, DEV_SEED), (True, int((ROOT / "blind.seed").read_text()))]
        for row in primary(key, split)
    }
    rows = cases(seed)
    if any(digest(r.claim) in old for r in rows):
        raise ValueError("overlap with original challenge")
    return {"commitment": commitment, "overlap": 0, "v3": score(rows, verdict)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    result = evaluate(int(args.key.read_text()))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("x") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(result["v3"]["overall"])
