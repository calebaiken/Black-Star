"""Verify archived file bytes before deserializing any PyTorch checkpoint."""

import argparse
import gzip
import json
from pathlib import Path

from .academy_followup_holdouts import external
from .check_artifacts import compare


def files(records, private=False):
    if private:
        for panel in ("A", "B"):
            c = json.loads((records / f"panel_{panel}.json").read_bytes())
            manifest = json.loads((records / panel / "predictions.json").read_bytes())
            yield f"{panel}/panel.seed", c["key_sha256"]
            yield f"{panel}/panel.jsonl", c["rows_sha256"]
            for name, digest in manifest["files"].items():
                yield f"logs-{panel}/{name}", digest
    else:
        fits = json.loads(gzip.decompress((records / "training.json.gz").read_bytes()))
        for name, fit in fits.items():
            for label in ("last", "best"):
                yield f"study/{name}/{label}.pt", fit["checkpoints"][label]["file_sha256"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument(
        "--external", action="store_true", help="check both panels and prediction files"
    )
    p.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    args = p.parse_args()
    root = external(args.root) if args.external else args.root
    results = compare(root, files(args.records, args.external))
    print(json.dumps(results, indent=2))
    if results["errors"]:
        raise SystemExit(1)
