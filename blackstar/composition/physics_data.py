"""Synthetic orbits for three independent clock panels and weighted free graphs."""

import base64
import itertools
import math
import random
from collections import Counter

import numpy as np
import torch

from ..generalization.partition import sha
from ..geometry.data import as_real, starts
from ..geometry.design import SCALE, orbit
from ..geometry.particles import Particles
from ..geometry.records import locked
from .design import STAGES

CLOCKS = ("duffing", "unit", "variable")
NETWORK_SPLITS = ("id", "scale", "size", "star", "law", "shape", "symmetry")


def _previous():
    occupied = set()
    radii = set()
    for stage in STAGES:
        for part in ("development", "test"):
            for panel in locked(f"{stage}_{part}").values():
                occupied.update(orbit(x) for x in panel["graph"])
                radii.update(row["radius"] for row in panel["oscillator"])
    if len(occupied) != 1448 or len(radii) != 386:
        raise ValueError("historical geometric catalogue changed")
    return occupied, radii


def _clocks(rng, cfg, reserved, system):
    parts = {
        "train": cfg["train"] // 4,
        "validation": cfg["validation"] * 2,
        "id": cfg["clock"],
        "scale": cfg["clock"],
    }
    if system == "variable":
        parts.update(frequency=cfg["clock"], joint=cfg["clock"])
    out = {}
    for panel, count in parts.items():
        large = panel in ("scale", "joint")
        lo, hi = (16_000, 21_000) if large else (4000, 10_000)
        pool = [n for n in range(lo, hi + 1) if n % 500 and n not in reserved]
        radii = rng.sample(pool, count)
        reserved.update(radii)
        levels = (169, 196, 225, 256) if panel in ("frequency", "joint") else (64, 81, 121, 144)
        out[panel] = [
            {
                "radius": a,
                "phase": rng.randrange(1_000_000),
                "drive": 0,
                "k": levels[i % 4] if system == "variable" else 100,
            }
            for i, a in enumerate(radii)
        ]
    return out


def _graph(rng, n, panel, i, reserved):
    large = panel == "scale"
    h = 21_000 if large else 8600
    lo, hi = (17_000, 24_000) if large else (5500, 10_000)
    for _ in range(10_000):
        points = [[rng.randint(-h, h), rng.randint(-h, h)] for _ in range(n)]
        key = orbit({"q": points})
        if min(key) > 0 and lo**2 <= sum(key) / len(key) <= hi**2 and key not in reserved:
            break
    else:
        raise ArithmeticError("no available orbit")
    reserved.add(key)
    shift = [rng.randint(-1800, 1800) - round(sum(r[j] for r in points) / n) for j in range(2)]
    topology = "star" if panel == "star" else ("cycle" if i % 2 else "path")
    order = rng.sample(range(n), n)
    pairs = (
        [(order[0], j) for j in order[1:]]
        if topology == "star"
        else list(itertools.pairwise(order))
    )
    if topology == "cycle":
        pairs.append((order[0], order[-1]))
    return {
        "q": [[x + y for x, y in zip(pt, shift, strict=True)] for pt in points],
        "p": [[rng.randint(-3000, 3000) for _ in range(2)] for _ in points],
        "mass": rng.sample(range(6500, 15_001), n),
        "edges": [[a, b, rng.randint(5000, 14_000)] for a, b in pairs],
        "topology": topology,
        "alpha2": 3 if panel == "law" else 1 + (i // 2) % 2,
        "law": "exponential" if panel == "shape" else "algebraic",
    }


def _graphs(rng, cfg, reserved, options):
    out = {}
    for panel in ("train", "validation", *NETWORK_SPLITS):
        sizes = options["sizes"]
        count = cfg["per_size"]
        if panel == "train":
            count = cfg["train"] // len(sizes)
        elif panel == "validation":
            count = cfg["validation"]
        elif panel == "size":
            sizes = options["held"]
            count *= 2
        elif panel == "star":
            sizes = [n for n in sizes if n >= 4]
        elif panel == "symmetry":
            sizes = sizes + options["held"]
            count = cfg["symmetry"]
        out[panel] = [_graph(rng, n, panel, i, reserved) for n in sizes for i in range(count)]
    return out


def descriptors(plan):
    shapes, radii = _previous()
    design = {}
    for stage, cfg in plan["stages"].items():
        rng = random.Random(cfg["draw"])
        data = {system: _clocks(rng, cfg, radii, system) for system in CLOCKS}
        data["graph"] = _graphs(rng, cfg, shapes, plan["network"])
        design[stage] = data
    return design


def audit(data):
    shapes, radii = _previous()
    stats = {}
    for stage, panels in data.items():
        stats[stage] = {}
        for system, splits in panels.items():
            stats[stage][system] = {}
            for panel, rows in splits.items():
                graph = system == "graph"
                keys = [orbit(r) if graph else r["radius"] for r in rows]
                old = shapes if graph else radii
                if set(keys) & old or len(set(keys)) != len(keys):
                    raise ValueError(f"reused physical group: {stage}/{system}/{panel}")
                old.update(keys)
                factors = (
                    [f"{len(r['q'])}/{r['topology']}/{r['alpha2']}/{r['law']}" for r in rows]
                    if graph
                    else [str(r["k"]) for r in rows]
                )
                stats[stage][system][panel] = {
                    "groups": len(keys),
                    "group_sha256": sha(keys),
                    "strata": dict(Counter(factors)),
                }
    return {
        "physical_groups": stats,
        "distinct_new_radii": len(radii) - 386,
        "distinct_new_shapes": len(shapes) - 1448,
        "historical_exclusions": {"radii": 386, "shapes": 1448},
    }


def banks(plan, stage, seed):
    cfg = plan["stages"][stage]
    rng = random.Random(f"mechanics-batch-{seed}")
    count, batch = cfg["train"], plan["training"]["batch"]
    steps = cfg.get("steps", plan["training"]["steps"])
    sizes = plan["network"]["sizes"]
    per_size = count // len(sizes)
    if count % len(sizes) or per_size % batch:
        raise ValueError("whole fixed-size batches required")
    result = {"graph": [], "clock": []}
    while len(result["clock"]) < steps:
        order = rng.sample(range(count), count)
        chunks = []
        for offset in range(0, count, per_size):
            ids = rng.sample(range(offset, offset + per_size), per_size)
            chunks.extend(ids[j : j + batch] for j in range(0, per_size, batch))
        result["graph"].extend(rng.sample(chunks, len(chunks)))
        result["clock"].extend(order[j : j + batch] for j in range(0, count, batch))
    return {k: v[:steps] for k, v in result.items()}


def clock_input(rows, system, views=4):
    if system not in CLOCKS or views != 4:
        raise ValueError("expected four views per registered oscillator")
    _, z = starts("duffing" if system == "duffing" else "harmonic", rows, views)
    k = as_real([[r["k"]] for r in rows]).repeat_interleave(views, 0) / 100
    return z, k


def graph_input(rows):
    n = len(rows[0]["q"])
    a = torch.zeros(len(rows), n, n, dtype=torch.float64)
    for i, row in enumerate(rows):
        for left, right, weight in row["edges"]:
            if not 0 <= left < n or not 0 <= right < n or left == right or a[i, left, right]:
                raise ValueError("duplicate or invalid edge")
            a[i, left, right] = a[i, right, left] = weight / SCALE
    q = as_real([r["q"] for r in rows]) / SCALE
    p = as_real([r["p"] for r in rows]) / SCALE
    mass = as_real([r["mass"] for r in rows]).unsqueeze(-1) / SCALE
    alpha = as_real([[r["alpha2"]] for r in rows]) / 2
    return Particles(q, p, mass, a), alpha


def blocks(rows):
    cursor = 0
    while cursor < len(rows):
        n = len(rows[cursor]["q"])
        end = cursor + 1
        while end < len(rows) and len(rows[end]["q"]) == n:
            end += 1
        yield n, cursor, rows[cursor:end]
        cursor = end


def encode_array(value):
    """Portable little-endian binary64 references inside a hashed JSON document."""
    data = np.asarray(value, dtype="<f8")
    if not np.isfinite(data).all():
        raise ArithmeticError("nonfinite array")
    return {"shape": list(data.shape), "f64": base64.b64encode(data.tobytes()).decode("ascii")}


def decode_array(record):
    raw = base64.b64decode(record["f64"], validate=True)
    if math.prod(record["shape"]) * 8 != len(raw):
        raise ValueError("wrong reference size")
    values = np.frombuffer(raw, dtype="<f8").reshape(record["shape"]).astype(np.float64)
    if not np.isfinite(values).all():
        raise ArithmeticError("nonfinite reference")
    return torch.from_numpy(values)
