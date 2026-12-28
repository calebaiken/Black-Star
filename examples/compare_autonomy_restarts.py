"""Classify differing checkpoint files from two trusted local CPU runs by content."""

import argparse
from collections import Counter
from pathlib import Path

import torch

from blackstar.autonomy.design import ARCHIVE, STUDIES
from blackstar.autonomy.run import stable
from blackstar.composition.train import state_digest
from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.geometry.records import publish, read, require_hash
from blackstar.training import load
from examples.review_autonomy import require

CLOCKS = ("seconds", "tokens_per_second", "update_ns")


def without_clocks(state):
    """Remove exactly three time-derived log fields, leaving all states and histories."""
    log = state["log"].copy()
    clocks = {key: log.pop(key) for key in CLOCKS}
    return state_digest({**state, "log": log}), clocks


def ledger(root):
    rows = read(root / "training.json.gz")
    require_hash(rows, read(root / "lock.json")["training_sha256"], "fit records")
    return rows


def compare(first, repeat):
    counts = Counter()
    changed = Counter()
    messages = {}
    for study in (*STUDIES, "order"):
        for stage in ("pilot", "confirm"):
            rel = Path("programs", stage, "order") if study == "order" else Path(study, stage)
            a, b = ledger(ARCHIVE / rel / "lock"), ledger(repeat / rel / "lock")
            require(stable(a) == stable(b), "training values")
            for old, new in zip(a, b, strict=True):
                cell = f"{old['name']}-{old['seed']}"
                for key, v in old["checkpoints"].items():
                    other = new["checkpoints"][key]
                    f = rel / "training" / cell / (key + ".pt")
                    p, q = first / f, repeat / f
                    require(
                        file_sha(p) == v["file_sha256"] and file_sha(q) == other["file_sha256"],
                        "unverified bytes",
                    )
                    same = v["file_sha256"] == other["file_sha256"]
                    counts[key + ("_identical" if same else "_different")] += 1
                    if key == "last":
                        original, c = without_clocks(load(p))
                        second, d = without_clocks(load(q))
                        require(original == second, "nonclock restart value changed")
                        messages[f.as_posix()] = original
                        changed.update(k for k in CLOCKS if c[k] != d[k])
                    elif not same:
                        require(
                            state_digest(load(p)) == state_digest(load(q)), "snapshot contents"
                        )
    return {
        "files": dict(counts),
        "clocks_changed": dict(changed),
        "restarts": len(messages),
        "matched_restart_content_sha256": sha(messages),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("repeat", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = compare(args.first, args.repeat)
    if args.output:
        publish(args.output, result)
    print(result)
