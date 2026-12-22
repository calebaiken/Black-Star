"""Independent initial conditions and round-sphere references. One group per angular speed."""

import math
import random

import numpy as np

from ..composition.design import STAGES
from ..composition.manifold import reference
from ..composition.physics_data import decode_array, encode_array
from ..generalization.partition import sha
from .design import epochs


def _sample(rng, radius, fast, seen):
    # Draw colatitude and azimuth independently of the velocity direction.
    theta = 2 * math.atan(rng.uniform(0.45, 0.90))
    phi = rng.uniform(-math.pi, math.pi)
    a = rng.uniform(0, 2 * math.pi)
    rate = rng.uniform(1.25, 1.70) if fast else rng.uniform(0.4, 1.1)
    key = round(rate, 10)
    if key in seen:
        raise ValueError("repeated geodesic up to rigid motion and time shift")
    seen.add(key)
    e = np.array([math.cos(phi), math.sin(phi), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    x = radius * (math.sin(theta) * e + math.cos(theta) * z)
    u = math.cos(theta) * e - math.sin(theta) * z
    v = radius * rate * (math.cos(a) * u + math.sin(a) * np.cross(z, e))
    return {"dimension": 2, "radius": radius, "x": x.tolist(), "v": v.tolist()}, rate


def panel(plan, cfg, rng, split, seen):
    development = split in ("train", "validation")
    n = cfg[split] if development else cfg["groups"]
    length = cfg.get("length", plan["steps"])
    rows, rate = zip(*[_sample(rng, plan["radius"], split == "fast", seen) for _ in range(n)])
    states = np.array([r["x"] + r["v"] for r in rows])
    inputs = {"initial": encode_array(states), "length": length}
    audit = {
        "groups": n,
        "group_sha256": sha(rate),
        "max_tangency": float(np.abs((states[:, :3] * states[:, 3:]).sum(1)).max()),
    }
    if development:
        labels = -(np.array(rate) ** 2)[:, None] * states[:, :3]
        # Independent second difference on the ambient trajectory at t=0.
        delta = 1e-4
        theta = np.array(rate)[:, None] * delta
        stencil = 2 * (states[:, :3] * np.cos(theta) - states[:, :3]) / delta**2
        error = float(np.abs(stencil - labels).max())
        if error > 5e-7:
            raise ArithmeticError("bad ambient acceleration")
        audit["second_difference_max"] = error
        return {"inputs": inputs, "acceleration": encode_array(labels)}, None, audit
    checks = [reference(r, length, plan["duration"], plan["reference"]) for r in rows]
    audit.update(
        analytic_max=max(x["gap"] for x in checks),
        refinement_max=max(x["change"] for x in checks),
        adaptive_calls=sum(x["calls"] for x in checks),
    )
    y = np.stack([decode_array(x["states"]).numpy() for x in checks])
    return inputs, {"states": encode_array(y), "groups": [sha(w) for w in rate]}, audit


def design(plan):
    if plan["radius"] <= 2.40:
        raise ValueError("expected a new geometry outside the historical range")
    audit, records, seen = {}, {}, set()
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        audit[stage] = {}
        dev, inputs, refs = {}, {}, {}
        for split in ("train", "validation", "id", "fast"):
            x, y, audit[stage][split] = panel(plan, cfg, rng, split, seen)
            if y is None:
                dev[split] = x
            else:
                inputs[split], refs[split] = x, y
        records[stage + "_development"] = dev
        records[stage + "_test"] = inputs
        records[stage + "_reference"] = refs
        t = plan["training"]
        records[stage + "_banks"] = {
            str(s): epochs(cfg["train"], t["batch"], cfg.get("steps", t["steps"]), s)
            for s in cfg["seeds"]
        }
    audit["distinct_speeds"] = len(seen)
    return records, audit
