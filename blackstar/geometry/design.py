"""Freeze fresh integer configuration descriptors, orbit exclusions and paired schedules."""

import argparse
import itertools
import random
from collections import Counter
from pathlib import Path

from ..generalization.partition import sha
from .records import CONFIG, publish, read

SCALE = 10_000
STAGES = ("smoke", "pilot", "confirm")
TRACKS = ("graph", "oscillator")


def orbit(row: dict) -> tuple[int, ...]:
    """Sorted squared distances in exact integer units. Necessary for congruence.

    A collision is rejected even for homometric, noncongruent point sets.
    Ignoring masses and momenta here can only make the exclusion more conservative.
    """
    return tuple(
        sorted(
            (x - u) ** 2 + (y - v) ** 2
            for (x, y), (u, v) in itertools.combinations(row["q"], 2)
        )
    )


def _particles(rng: random.Random, n: int, large: bool) -> dict:
    radius = 17_600 if large else 8800
    lo, hi = (13500, 18500) if large else (5500, 10000)
    for _ in range(1000):
        q = [[rng.randint(-radius, radius) for _ in range(2)] for _ in range(n)]
        distances = orbit({"q": q})
        if lo**2 * len(distances) <= sum(distances) <= hi**2 * len(distances):
            break
    else:
        raise ArithmeticError("shape draw exhausted")
    center = [rng.randint(-2000, 2000) - round(sum(row[k] for row in q) / n) for k in range(2)]
    return {
        "q": [[a + b for a, b in zip(node, center, strict=True)] for node in q],
        "p": [[rng.randint(-3200, 3200) for _ in range(2)] for _ in q],
        "mass": [rng.randint(7000, 14000) for _ in q],
    }


def _clock(rng: random.Random, count: int, large: bool, reserved: set[int]):
    lo, hi = (13000, 18000) if large else (4500, 10000)
    # Reserve historical quarter-unit radii. Never reuse an amplitude across roles.
    pool = [a for a in range(lo, hi + 1) if a % 2500 and a not in reserved]
    amplitudes = rng.sample(pool, count)
    reserved.update(amplitudes)
    return [
        {"radius": a, "phase": rng.randrange(10**6), "drive": rng.randrange(10**6)}
        for a in amplitudes
    ]


def descriptors(plan: dict):
    """One catalogue per role. Four quadrants and five systems share a clock group."""
    reserved = set()
    out = {}
    small = plan["graph"]["train_sizes"]
    big = plan["graph"]["held_sizes"]
    for stage in STAGES:
        cfg = plan["study"][stage]
        rng = random.Random(cfg["draw"])
        counts = {
            "train": (
                small,
                cfg["train"] // len(small),
                cfg["train"] // plan["oscillator"]["phases"],
            ),
            "validation": (small, cfg["validation_graph"], cfg["validation_groups"]),
            "id": (small, cfg["test_graph"], cfg["test_groups"]),
            "ood": (small, cfg["test_graph"], cfg["test_groups"]),
            "size": (big, cfg["size_graph"], 0),
            "symmetry": (small + big, cfg["symmetry_graph"], 0),
        }
        splits = {}
        for split, (sizes, per_size, groups) in counts.items():
            splits[split] = {
                "graph": [
                    _particles(rng, n, split == "ood") for n in sizes for _ in range(per_size)
                ],
                "oscillator": _clock(rng, groups, split == "ood", reserved),
            }
        out[stage] = splits
    return out


def audit(data: dict) -> dict:
    seen = {k: set() for k in TRACKS}
    counts = {}
    for stage, parts in data.items():
        counts[stage] = {}
        for name, rows in parts.items():
            counts[stage][name] = {}
            for key, signature in (("graph", orbit), ("oscillator", lambda r: r["radius"])):
                signatures = [signature(r) for r in rows[key]]
                if len(set(signatures)) != len(signatures) or seen[key].intersection(
                    signatures
                ):
                    raise ValueError(f"reused {key} orbit: {stage}/{name}")
                seen[key].update(signatures)
                counts[stage][name][key] = {
                    "groups": len(signatures),
                    "orbit_sha256": sha(signatures),
                }
    return {
        "partitions": counts,
        "distinct_orbits": {k: len(v) for k, v in seen.items()},
        "between_orbit_collisions": 0,
    }


def steps(plan, stage):
    return plan["study"][stage].get("steps", plan["training"]["steps"])


def bank(plan, stage, seed):
    """One joint bank per seed. Each complete pass exposes every row once."""
    cfg = plan["study"][stage]
    n = cfg["train"]
    sizes = plan["graph"]["train_sizes"]
    per_size = n // len(sizes)
    batch = plan["training"]["batch"]
    if n % len(sizes) or per_size % batch or seed not in cfg["seeds"]:
        raise ValueError("incompatible bank")
    rng = random.Random(seed)
    rows = []
    while len(rows) < steps(plan, stage):
        clock = rng.sample(range(n), n)
        group = {
            d: rng.sample(range(i * per_size, (i + 1) * per_size), per_size)
            for i, d in enumerate(sizes)
        }
        for start in range(0, per_size, batch):
            for d in rng.sample(sizes, len(sizes)):
                move = {
                    "turn": rng.randrange(10**6),
                    "reflect": rng.randrange(2),
                    "shift": [rng.randint(-5000, 5000) for _ in range(2)],
                    "perm": rng.sample(range(d), d),
                }
                rows.append(
                    {
                        "n": d,
                        "motion": move,
                        "graph": group[d][start : start + batch],
                        "oscillator": clock[:batch],
                    }
                )
                del clock[:batch]
    rows = rows[: steps(plan, stage)]
    if stage != "smoke":
        for k in TRACKS:
            exposure = Counter(i for row in rows for i in row[k])
            if len(exposure) != n or set(exposure.values()) != {len(rows) * batch // n}:
                raise ValueError("unmatched exposure")
    return rows


def freeze(path: Path):
    if path.exists():
        raise FileExistsError(path)
    plan = read(CONFIG)
    data = descriptors(plan)
    index = {"config_sha256": sha(plan), "orbit_audit": audit(data), "records": {}}
    for stage, parts in data.items():
        seeds = plan["study"][stage]["seeds"]
        for role, value in [
            ("development", {k: parts[k] for k in ("train", "validation")}),
            ("test", {k: v for k, v in parts.items() if k not in ("train", "validation")}),
            ("banks", {str(s): bank(plan, stage, s) for s in seeds}),
        ]:
            key = f"{stage}_{role}"
            publish(path / f"{key}.json.gz", value)
            index["records"][key] = sha(value)
    publish(path / "index.json", index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    freeze(parser.parse_args().directory)
