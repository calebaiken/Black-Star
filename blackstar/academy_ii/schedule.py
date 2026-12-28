"""Build once, reorder whole batches, and check both scheduled and actual exposure."""

import random
from collections import Counter

from ..generalization.partition import sha
from .problems import FAMILIES, validate

ORDERS = ("shuffle", "strict", "replay", "reverse")


def _check(rows):
    for r in rows:
        if r.split != "train" or r.anchor or r.family not in FAMILIES:
            raise ValueError("training data only")
        validate(r)
    if len({r.id for r in rows}) != len(rows):
        raise ValueError("repeated row in training pool")


def bank(rows, seed, steps=300, batch=16):
    _check(rows)
    if steps < 3 or steps % 3 or batch < 1:
        raise ValueError("positive batch and a multiple of three steps required")
    batches = []
    for family in FAMILIES:
        pool = [i for i, r in enumerate(rows) if r.family == family]
        if not pool or len(pool) % batch:
            raise ValueError("expected full homogeneous batches")
        rng = random.Random(f"bank/{seed}/{family}")
        stream = []
        while len(stream) < steps // 3:
            rng.shuffle(pool)
            stream.extend(tuple(pool[i : i + batch]) for i in range(0, len(pool), batch))
        batches.extend(stream[: steps // 3])
    return tuple(batches)


def _replay(groups, seed):
    """At 300 steps use 75 A, then 15 A + 85 L, then 10 A + 15 L + 100 P."""
    n = len(groups[0])
    left = max(1, 3 * n // 4)
    middle = min(n - left, 15 * n // 100)
    later = max(1, 85 * n // 100)
    stages = [(left, 0, 0), (middle, later, 0), (n - left - middle, n - later, n)]
    pools = [iter(g) for g in groups]
    order = []
    rng = random.Random(f"replay/{seed}")
    for counts in stages:
        stage = [i for i, count in enumerate(counts) for _ in range(count)]
        rng.shuffle(stage)
        order.extend(next(pools[i]) for i in stage)
    return tuple(order)


def _heterogeneous(groups, seed, batch):
    # A separate factor. Interleave individual examples from three family streams.
    streams = [[i for b in g for i in b] for g in groups]
    rng = random.Random(f"heterogeneous/{seed}")
    ids = []
    for triplet in zip(*streams, strict=True):
        order = list(triplet)
        rng.shuffle(order)
        ids.extend(order)
    return tuple(tuple(ids[i : i + batch]) for i in range(0, len(ids), batch))


def verify_plan(rows, plan, reference, *, heterogeneous=False):
    if len(plan) != len(reference) or not reference:
        raise ValueError("incomplete schedule")
    for b in plan:
        if len(b) != len(reference[0]) or any(
            type(i) is not int or not 0 <= i < len(rows) or rows[i].split != "train" for i in b
        ):
            raise ValueError("batch contains an invalid or non-training index")
        if (len({rows[i].family for i in b}) > 1) != heterogeneous:
            raise ValueError("batch homogeneity is a separate factor")
    if heterogeneous:
        if Counter(i for b in plan for i in b) != Counter(i for b in reference for i in b):
            raise ValueError("unmatched row exposure")
    elif Counter(map(tuple, plan)) != Counter(map(tuple, reference)):
        raise ValueError("minibatch multiset changed")


def plans(rows, seed, steps=300, batch=16, *, frozen=None):
    reference = bank(rows, seed, steps, batch)
    if frozen is not None:
        stored = tuple(map(tuple, frozen))
        if stored != reference:
            raise ValueError("minibatches differ from frozen bank")
        reference = stored
    shuffled = list(reference)
    random.Random(f"schedule/{seed}").shuffle(shuffled)
    groups = [tuple(b for b in shuffled if rows[b[0]].family == f) for f in FAMILIES]
    orders = {
        "shuffle": tuple(shuffled),
        "strict": tuple(b for group in groups for b in group),
        "replay": _replay(groups, seed),
        "reverse": tuple(b for group in reversed(groups) for b in group),
    }
    if batch >= 3:
        orders["heterogeneous"] = _heterogeneous(groups, seed, batch)
    for key, order in orders.items():
        verify_plan(rows, order, reference, heterogeneous=key == "heterogeneous")
    return orders


def occurrences(plan):
    """Row ID and zero-based visit, including on an interrupted run."""
    counts = Counter()
    for batch in plan:
        visits = []
        for i in batch:
            visits.append((i, counts[i]))
            counts[i] += 1
        yield visits


def exposure(rows, plan):
    by_id, by_group, by_family, by_level = Counter(), Counter(), Counter(), Counter()
    for batch in plan:
        for i in batch:
            r = rows[i]
            by_id[r.id] += 1
            by_group[r.group] += 1
            by_family[r.family] += 1
            by_level[f"{r.family}/{r.difficulty}"] += 1
    return {"prompts": by_id, "groups": by_group, "families": by_family, "difficulty": by_level}


def manifest(rows, seed, steps=300, batch=16):
    orders = plans(rows, seed, steps, batch)
    signature = exposure(rows, orders["shuffle"])
    data = {}
    for name, plan in orders.items():
        if exposure(rows, plan) != signature:
            raise ValueError("unmatched exposure")
        windows = []
        for start in range(0, steps, 25):
            windows.append(
                dict(Counter(rows[i].family for b in plan[start : start + 25] for i in b))
            )
        data[name] = {
            "ordered_sha256": sha(plan),
            "multiset_sha256": sha(sorted(plan)),
            "family_draws_per_25_updates": windows,
        }
    return {"seed": seed, "steps": steps, "batch": batch, "exposure": signature, "plans": data}


def log_visit(log, indices):
    for i in indices:
        key = str(i)
        log["exposure"][key] = log["exposure"].get(key, 0) + 1
