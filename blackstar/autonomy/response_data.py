"""New independent graph groups. Replay earlier group draws without solving the IVPs."""

from pathlib import Path

import numpy as np

from ..composition.design import STAGES
from ..geometry.records import read, require_hash
from .design import ARCHIVE, epochs
from .laws_data import FAMILIES, _clock, _graph, block, previous


def prior():
    old = read(Path("configs/autonomy_laws.json"))
    index = read(ARCHIVE / "laws/design/index.json")
    require_hash(old, index["config_sha256"], "previous law generator")
    radii, shapes = previous()
    params = set()
    for stage in STAGES:
        rng = np.random.default_rng(old["stages"][stage]["draw"])
        for system, factory, used in (("clock", _clock, radii), ("graph", _graph, shapes)):
            for panel in ("train", "validation", *old[system]["panels"]):
                audit = index["audit"][stage][system][panel]
                rows = [
                    row
                    for _ in range(audit["groups"])
                    for row in factory(rng, panel, old["probes"], used)
                ]
                require_hash([x["group"] for x in rows], audit["groups_sha256"], "prior groups")
                if system == "graph":
                    params.update(tuple(x["theta"]) for x in rows)
                if panel == "noise":
                    # Position-independent measurement draws consumed by the earlier design.
                    shape = (len(rows), old[system]["window"])
                    if system == "graph":
                        shape = (*shape, len(rows[0]["mass"]), 2)
                    rng.normal(size=shape)
    return shapes, params


def design(plan):
    seen, params = prior()
    before = len(seen), len(params)
    audit = {"prior_shapes": before[0], "prior_coefficients": before[1]}
    result = {}
    for stage in STAGES:
        spec = plan["stages"][stage]
        rng = np.random.default_rng(spec["draw"])
        dev, inputs, labels, audit[stage] = {}, {}, {}, {}
        for panel in ("train", "validation", *plan["graph"]["panels"]):
            count = {
                "train": spec["train"] // len(FAMILIES["graph"]),
                "validation": spec["valid_groups"],
            }.get(panel, spec["groups"])
            data, ref, checks, theta = block(plan, stage, "graph", rng, panel, count, seen)
            if len(set(theta)) != len(theta) or not params.isdisjoint(theta):
                raise ValueError("graph law reuse")
            params.update(theta)
            audit[stage][panel] = checks
            if panel in ("train", "validation"):
                dev[panel] = {"inputs": data, "forces": ref["forces"]}
            else:
                labels[panel], inputs[panel] = ref, data
        result[stage + "_development"] = {"graph": dev}
        result[stage + "_test"] = {
            "graph": inputs,
            "length": {"graph": spec.get("length", plan["graph"]["steps"])},
        }
        result[stage + "_reference"] = {"graph": labels}
        cfg = plan["training"]
        result[stage + "_banks"] = {
            str(s): epochs(spec["train"], cfg["batch"], spec.get("steps", cfg["steps"]), s)
            for s in spec["seeds"]
        }
    audit.update(new_shapes=len(seen) - before[0], new_coefficients=len(params) - before[1])
    return result, audit
