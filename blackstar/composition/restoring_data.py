"""Exclude old orbits even after uniform rescaling. Sample each panel separately."""

import math
import random

from ..generalization.partition import sha
from ..geometry.design import orbit
from .design import STAGES, Study
from .physics_data import _graph, _previous, banks, blocks
from .physics_reference import network


def normalized(key):
    divisor = math.gcd(*key)
    if divisor == 0:
        raise ValueError("degenerate shape")
    return tuple(n // divisor for n in key)


def historical_shapes():
    history, _ = _previous()
    physics = Study("physics")
    for stage in STAGES:
        for role in ("development", "test"):
            for panel in physics.data(stage, role)["graph"].values():
                history.update(orbit(row) for row in panel["inputs"])
    return {normalized(t) for t in history}


def _new(rng, n, section, index, seen):
    for _ in range(256):
        r = _graph(rng, n, "scale" if section == "far" else section, index, set())
        if section == "far":
            r["q"] = [[2 * x, 2 * y] for x, y in r["q"]]
        key = normalized(orbit(r))
        if key not in seen:
            seen.add(key)
            return r
    raise ArithmeticError("shape redraw limit")


def design(plan):
    seen = historical_shapes()
    count = len(seen)
    results, checks = {}, {}
    sizes = plan["network"]["sizes"]
    for stage, cfg in plan["stages"].items():
        rng = random.Random(cfg["draw"])
        checks[stage] = {}
        results[stage + "_banks"] = {
            str(i): {"graph": banks(plan, stage, i)["graph"]} for i in cfg["seeds"]
        }
        dev, test = {}, {}
        for k in ("train", "validation", "id", "scale", "far", "law", "symmetry"):
            train = k in ("train", "validation")
            nrows = {
                "train": cfg["train"] // len(sizes),
                "validation": cfg["validation"],
                "symmetry": cfg["symmetry"],
            }.get(k, cfg["per_size"])
            rows = [_new(rng, n, k, i, seen) for n in sizes for i in range(nrows)]
            section = checks[stage][k] = {
                "groups": len(rows),
                "normalized_shape_sha256": sha([normalized(orbit(r)) for r in rows]),
            }
            targets = {}
            if k != "symmetry":
                for size, _, block in blocks(rows):
                    targets[str(size)], section[str(size)] = network(block, plan, stage, train)
            part = dev if train else test
            part[k] = {"inputs": rows, "targets": targets}
        results[stage + "_development"] = {"graph": dev}
        results[stage + "_test"] = {"graph": test}
    return results, {
        "prior_shapes": count,
        "new_shapes": len(seen) - count,
        "references": checks,
    }
