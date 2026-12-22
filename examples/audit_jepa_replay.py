"""Compare decoded state in two trusted archives. Never use untrusted pickle data."""

import argparse
import struct
from collections import Counter
from pathlib import Path

import torch

from blackstar.geometry.records import publish
from blackstar.training import load as checkpoint

from .repeat_composition import load, read, require
from .review_jepa import ROOT, hash_file

TIMING = {"seconds", "tokens_per_second", "update_ns"}


def equal(a, b, path=()):
    """Exact tensor bytes and decoded scalar values, allowing different file encodings."""
    where = ".".join(map(str, path))
    require(type(a) is type(b), f"different types at {where}")
    if isinstance(a, torch.Tensor):
        require(a.dtype == b.dtype and a.shape == b.shape, f"different tensor at {where}")

        def raw(t):
            return t.detach().contiguous().reshape(-1).view(torch.uint8)

        same = torch.equal(raw(a), raw(b))
    elif isinstance(a, dict):
        require(a.keys() == b.keys(), f"changed keys at {where}")
        for k in a:
            equal(a[k], b[k], (*path, k))
        return
    elif isinstance(a, (tuple, list)):
        require(len(a) == len(b), f"different lengths at {where}")
        for i, (x, y) in enumerate(zip(a, b, strict=True)):
            equal(x, y, (*path, i))
        return
    elif isinstance(a, float):
        same = struct.pack(">d", a) == struct.pack(">d", b)
    else:
        same = a == b
    require(same, f"different value at {where}")


def check_state(a, b, last):
    """The only fields eligible for exclusion are three time readings on last.pt."""
    changed = []
    if last:
        a, b = ({**record, "log": dict(record["log"])} for record in (a, b))
        for key in sorted(TIMING):
            x, y = (record["log"].pop(key) for record in (a, b))
            if key == "update_ns":
                require(len(x) == len(y) == a["log"]["step"], "clock history length")
            if x != y:
                changed.append(key)
    equal(a, b)
    return changed


def compare(source, replay, study, stage):
    _, a, report = load(ROOT / study / stage)
    _, b, repeated = load(replay / study / "sealed" / stage)
    require(report["outputs_sha256"] == repeated["outputs_sha256"], "mismatched outputs")
    counts = Counter()
    diffs = Counter()
    for left, right in zip(a, b, strict=True):
        job = f"{left['name']}-{left['seed']}"
        require(job == f"{right['name']}-{right['seed']}", "fit mismatch")
        require(left["checkpoints"].keys() == right["checkpoints"].keys(), "checkpoint roles")
        for tag in left["checkpoints"]:
            file = Path(study) / stage / job / (tag + ".pt")
            x, y = source / file, replay / file
            first, second = (r["checkpoints"][tag] for r in (left, right))
            require(first["weights_sha256"] == second["weights_sha256"], "weight mismatch")
            u, v = hash_file(x), hash_file(y)
            require(u == first["file_sha256"] and v == second["file_sha256"], "unexpected file")
            changed = check_state(checkpoint(x), checkpoint(y), tag == "last")
            if u == v:
                counts["identical_bytes"] += 1
            elif changed:
                counts["timers_differ"] += 1
                diffs.update(changed)
            else:
                counts["same_decoded_values_different_bytes"] += 1
            counts["checked"] += 1
    return {**counts, "time_fields": dict(diffs)}


def audit(source, replay):
    receipt = read(replay / "complete.json")
    require(
        receipt["strict"] and source.resolve() != replay.resolve(), "need two trusted archives"
    )
    studies = {}
    # Never take paths from user-supplied study identifiers.
    for name in ("harmonic", "transfer", "trees"):
        for phase in ("pilot", "confirm"):
            key = name + "/" + phase
            record = receipt["studies"][key]
            item = compare(source, replay, name, phase)
            require(item["checked"] == record["weight_digests"], key)
            require(item["identical_bytes"] == record["identical_files"], key)
            studies[key] = item
    require(receipt["studies"].keys() == studies.keys(), "study coverage")
    return {"studies": studies, "excluded_from_last_log": sorted(TIMING)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.output, audit(args.source, args.replay))
