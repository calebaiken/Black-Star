"""Paired, post-primary diagnostic probes whose degrees never enter fitting."""

import json
import random
from dataclasses import replace
from pathlib import Path

from ..training import fingerprint
from .dataset import monomial
from .partition import sha

PLAN = Path("configs/transfer_followup.json")
ORIGINAL = Path("results/v05/followup_freeze.json")
FREEZE = Path("results/v05/followup_corrected.json")


def configuration():
    return json.loads(PLAN.read_text())


def probes(plan):
    rng = random.Random(plan["probe_seed"])
    result = []
    for n in plan["degrees"]:
        for a in rng.sample(range(26, 90), plan["per_degree"]):
            b = rng.randint(1, 9)
            varied_b = rng.randint(26, 89)
            larger = rng.randint(1201, 1999)
            for split, coefficient, offset, var, order in (
                ("canonical", a, b, "x", 0),
                ("reorder", a, b, "x", 1),
                ("commute", a, b, "x", 2),
                ("new_order", a, b, "x", 3),
                ("variable", a, b, "u", 0),
                ("joint", a, b, "u", 3),
                ("equal_width", a, varied_b, "x", 1),
                ("negative", -a, b, "x", 0),
                ("magnitude", larger, b, "x", 0),
                ("large_offset", a, larger, "x", 0),
            ):
                base = monomial(split, coefficient, n, offset)
                term = f"{coefficient}*{var}**{n}" if order < 2 else f"{var}**{n}*{coefficient}"
                text = f"{offset}+{term}" if order % 2 else f"{term}+{offset}"
                result.append(
                    replace(
                        base,
                        variable=var,
                        prompt="diff " + text,
                        answer=base.answer.replace(base.variable, var),
                    )
                )
    return result


def freeze():
    plan = configuration()
    rows = probes(plan)
    return {
        "sha256": fingerprint(rows),
        "config_sha256": sha(plan),
        "rows": len(rows),
        "distinct_targets": len({r.derivative for r in rows}),
    }
