"""Rebuildable transfer bank. Learned functions receive Observation objects only."""

import json
from collections import defaultdict
from importlib.resources import files
from random import Random

from ..conjecture.domains import GRID, Observation, coefficients, grammar
from ..conjecture.ir import Parts, identifier
from ..conjecture.panels import (
    Example,
    audit,
    euler,
    orbit,
    polynomial_field,
    program_terms,
    reachable,
)

VERSION = "transfer-bank-1"
PROFILES = ("smoke", "pilot", "qualification", "extended")


def restrictions(word):
    """Realize a signed Euler word as free colors and at most one capped color."""
    positives = [2 * t for t in word if t > 0]
    negatives = [-2 * t for t in word if t < 0]
    if len(negatives) > 1:
        return None
    parts = []
    if negatives:
        n = negatives[0]
        size = next((s for s in positives if n > s and n % s == 0), None)
        if size is None:
            return None
        positives.remove(size)
        parts.append(Parts(size, size, cap=n // size - 1))
    return tuple(parts + [Parts(s, s) for s in positives])


def build(domain, profile, parents, per_family, bank_seed=195241):
    prior = set(json.loads(files(__package__).joinpath("prior_targets.json").read_text()))
    pool = defaultdict(list)
    for index, c in enumerate(grammar(domain)):
        t = program_terms(c)
        key = orbit(domain, t)
        if key in prior or len(t) < 2:
            continue
        if domain == "A":
            system = restrictions(c.terms)
            if not system:
                continue
            capped = next((p.cap for p in system if p.cap), 0)
            family = (
                ("long_cap" if capped >= 2 else "binary_cap")
                if capped and len(t) == 3
                else "familiar"
            )
            if euler(system) != t:
                raise ValueError("Euler construction mismatch")
        else:
            mixed = sum(i * j > 0 for i, j, _ in t)
            family = ("two_mixed" if mixed == 2 else "all_mixed") if mixed >= 2 else "familiar"
            system = polynomial_field(t, 3 + index % 3)
        prior.add(key)
        pool[family].append((key, index, c, t, system))
    rows = []
    for family, bank in sorted(pool.items()):
        Random(f"{VERSION}/{bank_seed}/{domain}/{family}").shuffle(bank)
        # The first 32 per family are permanently reserved. Small all-mixed B
        # families use interleaved profile assignment to preserve disjointness.
        reserved = bank[:32]
        assigned = reserved[PROFILES.index(profile) :: 4][:per_family]
        if not assigned:
            raise ValueError("empty held-out family")
        groups = [("test", assigned)]
        if family == "familiar":
            training = bank[32 : 32 + 2 * parents]
            if len(training) < 2 * parents:
                raise ValueError("insufficient disjoint training parents")
            groups.extend([("train0", training[:parents]), ("train1", training[parents:])])
        for split, items in groups:
            for key, idx, c, t, system in items:
                obs = (
                    Observation("A", tuple((v,) for v in coefficients(system, 24).values))
                    if domain == "A"
                    else Observation("B", tuple((x, y, *system.at(x, y)) for x, y in GRID))
                )
                rows.append(
                    Example(
                        domain, split, family, VERSION, bank_seed, idx, (key,), system, t, obs
                    )
                )
    audit(rows)
    return rows


def manifest(rows, config):
    records = []
    for e in rows:
        r = e.record(set())
        r.update(
            generator=VERSION,
            novelty="N0"
            if e.split.startswith("train")
            else "N1"
            if e.family == "familiar"
            else "N2",
        )
        records.append(r)
    return {
        "generator": VERSION,
        "configuration": config,
        "examples": records,
        "digest": identifier(records),
    }


def validate(data):
    from ..conjecture.panels import restore

    if data["generator"] != VERSION or identifier(data["examples"]) != data["digest"]:
        raise ValueError("manifest digest mismatch")
    cfg = data["configuration"]
    expected = [
        e
        for d in cfg["domains"]
        for e in build(d, cfg["profile"], cfg["parents"], cfg["per_family"])
    ]
    if identifier(manifest(expected, cfg)["examples"]) != data["digest"]:
        raise ValueError("manifest differs from reconstruction")
    rows = [restore(r) for r in data["examples"]]
    audit(rows)
    return rows


def supervision(e):
    return e.observation, reachable(e.domain, e.target)[1]
