"""Compare the complete state of repeated fits, including optimizer and RNG tensors."""

import argparse
from pathlib import Path

import torch

from blackstar.generalization.partition import write
from blackstar.training import load

RUNTIME = ("seconds", "tokens_per_second")


def same(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def compare(first, repeated):
    paths = sorted(p.relative_to(first) for p in first.glob("*/last.pt"))
    if not paths or paths != sorted(
        p.relative_to(repeated) for p in repeated.glob("*/last.pt")
    ):
        raise ValueError("missing restart checkpoints")
    mismatches = {}
    for path in paths:
        a, b = load(first / path), load(repeated / path)
        for state in (a, b):
            if set(state) != {"model", "optimizer", "scheduler", "log", "rng"}:
                raise ValueError("unexpected checkpoint format")
            for field in RUNTIME:
                del state["log"][field]
        diff = [k for k in sorted(a) if not same(a[k], b[k])]
        if diff:
            mismatches[path.parent.name] = diff
    return {
        "restarts": len(paths),
        "excluded_log_keys": list(RUNTIME),
        "mismatches": mismatches,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("first", type=Path)
    p.add_argument("repeated", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    result = compare(args.first, args.repeated)
    write(args.output, result)
    print(result)
    if result["mismatches"]:
        raise SystemExit(1)
