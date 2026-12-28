"""New orbits and four phase views, using the checked PR #6 analytic and adaptive references."""

import random
from collections import Counter

from ..composition.design import STAGES
from ..composition.design import Study as Earlier
from ..composition.physics_data import _clocks, _previous
from ..composition.physics_reference import clocks
from ..generalization.partition import sha
from .design import banks


def history():
    _, radii = _previous()
    previous = Earlier("physics")
    for stage in STAGES:
        for role in ("development", "test"):
            for name, panel in previous.data(stage, role).items():
                if name != "graph":
                    radii.update(r["radius"] for part in panel.values() for r in part["inputs"])
    return radii


def record_group(rows, seen):
    radii = [row["radius"] for row in rows]
    if len(set(radii)) != len(rows) or set(radii) & seen:
        raise ValueError("reused orbit across trajectory windows")
    seen.update(radii)
    return {
        "groups": len(rows),
        "radii_sha256": sha(radii),
        "k_counts": dict(Counter(str(r["k"]) for r in rows)),
    }


def reference(plan, stage, system, rows, length):
    settings = {**plan, "stages": {stage: {"horizon": length}}}
    values, checks = clocks(rows, system, settings, stage, False)
    return values["states"], checks


def design(plan):
    seen = history()
    reserved = seen.copy()
    audit = {"prior_radii": len(seen), "prior_sha256": sha(sorted(seen)), "sections": {}}
    records = {}
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        out = audit["sections"][stage] = {}
        train, inputs, labels = {}, {}, {}
        for system in ("unit", "variable"):
            train[system], inputs[system], labels[system], out[system] = {}, {}, {}, {}
            parts = _clocks(rng, dict(cfg, validation=cfg["validation"] // 2), reserved, system)
            for split, rows in parts.items():
                development = split in ("train", "validation")
                length = (
                    (32 if system == "variable" else 4)
                    if development
                    else cfg.get("horizon", plan["clock"]["horizon"])
                )
                info = record_group(rows, seen)
                paths, info["reference"] = reference(plan, stage, system, rows, length)
                out[system][split] = info
                if development:
                    train[system][split] = {"inputs": rows, "states": paths}
                else:
                    inputs[system][split] = rows
                    labels[system][split] = paths
        records[f"{stage}_banks"] = banks(plan, stage, [i // 4 for i in range(cfg["train"])])
        records[f"{stage}_development"] = train
        records[f"{stage}_inputs"] = inputs
        records[f"{stage}_reference"] = labels
    audit["fresh_radii"] = len(seen) - audit["prior_radii"]
    return records, audit
