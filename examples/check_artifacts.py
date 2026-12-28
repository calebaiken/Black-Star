"""Check original checkpoint and prediction files against Git records before loading them.

This checks the archived run byte for byte. For regenerated weights with different timing
metadata use examples.audit_v05 and examples.check_restarts instead.
"""

import argparse
import hashlib
import json
from pathlib import Path


def expected_files(records, demo=False):
    def read(name):
        return json.loads((records / f"{name}.json").read_text(encoding="utf-8"))

    def pair(group, name, run):
        for part in ("last", "best"):
            yield f"{group}/{name}/{part}.pt", run["checkpoints"][part]["file_sha256"]

    training = read("training")["runs"]
    if demo:
        for name in ("D_extract-17", "nmu-17"):
            yield f"paired/{name}/last.pt", training[name]["checkpoints"]["last"]["file_sha256"]
        return
    for name, run in training.items():
        yield from pair("paired", name, run)
    for seed, group in read("followup")["training"].items():
        for method, run in group.items():
            yield from pair("followup", f"{method}-{seed}", run)

    for seed, group in read("width_training")["training"].items():
        for method, run in group.items():
            # fixed_digits reuses the original bidirectional_varied fit in followup.
            if method != "fixed_digits":
                yield from pair("width", f"{method}-{seed}", run)

    mechanics = read("guidance")
    for system, group in mechanics["runs"].items():
        for name, row in group.items():
            yield f"guidance/{system}/{name}/model.pt", row["checkpoint_sha256"]
    for row in mechanics["legacy"]:
        yield f"legacy/{row['method']}-{row['seed']}/model.pt", row["checkpoint_sha256"]
    for system, group in read("operators")["systems"].items():
        for name, row in group["fits"].items():
            yield f"operator/{system}/{name}/model.pt", row["file_sha256"]
    for method, group in read("pinn")["runs"].items():
        for row in group:
            yield f"pinn/{method}-{row['seed']}/model.pt", row["checkpoint_sha256"]
    for group in read("scores"):
        for name, row in group["methods"].items():
            yield f"final/{group['seed']}/{name}.jsonl", row["prediction_sha256"]


def compare(root, manifest):
    """Only read expected regular files within the chosen directory. Never load tensors."""
    root = root.resolve(strict=True)
    seen = set()
    errors = {}
    for name, expected in manifest:
        path = (root / name).resolve()
        if path in seen or not path.is_relative_to(root):
            raise ValueError(f"duplicate or external manifest path {name}")
        seen.add(path)
        if not path.is_file():
            errors[name] = "missing"
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            errors[name] = "SHA-256 mismatch"
    if not seen:
        raise ValueError("empty artifact manifest")
    return {"checked": len(seen), "matched": len(seen) - len(errors), "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="directory containing paired, followup, etc.")
    parser.add_argument("--demo", action="store_true", help="only the two seed 17 demo files")
    args = parser.parse_args()
    result = compare(args.root, expected_files(Path("results/v05"), args.demo))
    print(json.dumps(result, indent=2))
    if result["errors"]:
        raise SystemExit(1)
