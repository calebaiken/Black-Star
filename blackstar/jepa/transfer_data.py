"""Freeze independent clock and interaction panels with orbit-level exclusions."""

import itertools
import math
import random
from collections import Counter

import torch

from ..composition.design import STAGES
from ..composition.design import Study as Earlier
from ..composition.physics_data import _clocks, encode_array
from ..composition.physics_reference import _difference, clocks, network
from ..composition.restoring_data import _new, historical_shapes, normalized
from ..generalization.partition import sha
from ..geometry.data import starts
from ..geometry.design import orbit
from ..geometry.records import locked
from ..geometry.reference import exact_clock
from ..guidance.reference import adaptive
from .design import Study, banks
from .harmonic_data import history, record_group, reference


def exclusions():
    # H2 and H3 deliberately use one shared population.
    radii = history()
    shapes = historical_shapes()
    h = Study("harmonic")
    for stage in STAGES:
        for role in ("development", "inputs"):
            for sections in h.data(stage, role).values():
                for panel in sections.values():
                    rows = panel if role == "inputs" else panel["inputs"]
                    radii.update(r["radius"] for r in rows)
        for role in ("development", "test"):
            for panel in Earlier("restoring").data(stage, role)["graph"].values():
                shapes.update(normalized(orbit(row)) for row in panel["inputs"])
    return radii, shapes


def orbit_keys(system, rows):
    """Continuous time-shift invariants. Remove sign too on the damped linear spiral."""
    t, z = starts(system, rows, 4)
    q, v = z.unbind(-1)
    if system == "damped":
        omega = math.sqrt(0.99)
        u = (v + 0.1 * q) / omega
        log_radius = 0.5 * (q.square() + u.square()).log()
        return ((torch.atan2(-u, q) + 10 * omega * log_radius) % math.pi).view(-1, 4)
    if system == "driven":
        a = q + 0.1 * (2 * t[:, 0]).cos()
        b = v - 0.2 * (2 * t[:, 0]).sin()
        return (a.square() + b.square()).sqrt().view(-1, 4)
    raise ValueError("only open systems need these exclusions")


def separation(system, partitions):
    """Collapse repeated views of the same source and compare distinct groups only."""
    entries = []
    for position, row in enumerate(orbit_keys(system, partitions).tolist()):
        entries.extend((value, position) for value in row)
    entries.sort()
    if system == "damped":
        entries.append((entries[0][0] + math.pi, entries[0][1]))
    minimum = min(b - a for (a, i), (b, j) in itertools.pairwise(entries) if i != j)
    if minimum <= 1e-10:
        raise ValueError("unresolved or repeated open-system orbit")
    return minimum


def clock_references(plan, stage, system, rows, development):
    length = (
        4 if development else plan["stages"][stage].get("horizon", plan["clock"]["horizon"])
    )
    if system == "duffing":
        states, checks = reference(plan, stage, system, rows, length)
        extra = {}
        if development:
            labels, test = clocks(rows, "duffing", plan, stage, True)
            extra["force"] = labels["force"]
            checks["force_starts"] = test
        return states, checks, extra
    time, start = starts(system, rows, 4)
    h = plan["clock"]["dt"]
    cfg = plan["reference"]
    exact = exact_clock(system, time, start, h, length)
    tight, loose = [
        adaptive(system, time, start, h, length, cfg["rtol"] * f, cfg["atol"] * f)
        for f in (1, cfg["looser_factor"])
    ]
    checks = {
        "analytic_max": _difference(tight.numpy(), exact.numpy(), cfg["max"]),
        "tightening_max": _difference(tight.numpy(), loose.numpy(), cfg["max"]),
        "initial_max": _difference(start.numpy(), exact[:, 0].numpy(), 1e-12),
    }
    return encode_array(exact.numpy()), checks, {}


def networks(rng, plan, stage, seen):
    cfg = plan["stages"][stage]
    sizes = {
        "train": cfg["train"],
        "validation": cfg["graph_validation"],
        **{key: cfg["clock"] for key in ("id", "scale", "size", "star", "law")},
    }
    audit, dev, inputs, labels = {}, {}, {}, {}
    for panel, count in sizes.items():
        n = 6 if panel == "size" else 4
        rows = [_new(rng, n, panel, 2 * i, seen) for i in range(count)]
        training = panel in ("train", "validation")
        length = 8 if training else cfg.get("horizon", plan["network"]["horizon"])
        settings = {**plan, "stages": {stage: {"horizon": length}}}
        targets, checks = network(rows, settings, stage, False)
        audit[panel] = {
            "shapes": sha([normalized(orbit(r)) for r in rows]),
            "groups": count,
            "reference": checks,
            "topologies": dict(Counter(r["topology"] for r in rows)),
            "alpha2": dict(Counter(str(r["alpha2"]) for r in rows)),
        }
        if training:
            force, check = network(rows, settings, stage, True)
            audit[panel]["force_max"] = check["force_max"]
            dev[panel] = {"inputs": rows, **force, **targets}
        else:
            inputs[panel] = rows
            labels[panel] = targets["states"]
    return dev, inputs, labels, audit


def design(plan):
    seen, shapes = exclusions()
    reserved = seen.copy()
    earlier = [
        row
        for phase in STAGES
        for part in ("development", "test")
        for section in locked(f"{phase}_{part}").values()
        for row in section["oscillator"]
    ]
    open_rows = {k: list(earlier) for k in ("damped", "driven")}
    log = {"prior_shapes": len(shapes), "prior_radii": len(seen), "sections": {}}
    records = {}
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        dev, inputs, labels = {}, {}, {}
        audit = log["sections"][stage] = {}
        for system in ("duffing", "damped", "driven"):
            dev[system], inputs[system], labels[system], audit[system] = {}, {}, {}, {}
            parts = _clocks(rng, dict(cfg, validation=cfg["validation"] // 2), reserved, system)
            for split, rows in parts.items():
                if system == "driven":
                    for row in rows:
                        row["drive"] = rng.randrange(1_000_000)
                if system in open_rows:
                    open_rows[system].extend(rows)
                development = split in ("train", "validation")
                checks = record_group(rows, seen)
                states, checks["reference"], extra = clock_references(
                    plan, stage, system, rows, development
                )
                audit[system][split] = checks
                if development:
                    dev[system][split] = {"inputs": rows, "states": states, **extra}
                else:
                    inputs[system][split] = rows
                    labels[system][split] = states
        dev["graph"], inputs["graph"], labels["graph"], audit["graph"] = networks(
            rng, plan, stage, shapes
        )
        records[stage + "_banks"] = banks(plan, stage, [i // 4 for i in range(cfg["train"])])
        records[stage + "_development"] = dev
        records[stage + "_inputs"] = inputs
        records[stage + "_reference"] = labels
    log["min_trajectory_separation"] = {s: separation(s, rows) for s, rows in open_rows.items()}
    log["fresh_radii"] = len(seen) - log["prior_radii"]
    log["fresh_shapes"] = len(shapes) - log["prior_shapes"]
    return records, log
