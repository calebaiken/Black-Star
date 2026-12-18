"""Fresh crossed digit-width probes. Public design, withheld instances until lock."""

import argparse
import itertools
import json
import random
import secrets
from dataclasses import dataclass
from pathlib import Path

from ..training import fingerprint
from .partition import sha, write
from .probes import PLAN

CONFIG = Path("configs/operand_width.json")
FREEZE = Path("results/v05/width_freeze.json")


def configuration():
    cfg = json.loads(CONFIG.read_text())
    if Path(cfg["reader_plan"]) != PLAN:
        raise ValueError("unexpected reader plan")
    return {**cfg, "reader": json.loads(PLAN.read_text())}


@dataclass(frozen=True)
class Probe:
    prompt: str
    variable: str
    order: str
    a: int
    n: int
    b: int
    answer: str

    @property
    def widths(self):
        return str(len(str(self.a))) + str(len(str(self.b)))


def probes(seed, cfg):
    """Order by base draw, crossing both operand widths, variable and word order."""
    rng = random.Random(seed)
    rows = []
    for n in cfg["degrees"]:
        choices = []
        for low, high in cfg["ranges"]:
            a = rng.sample(range(low, high + 1), cfg["per_degree"])
            # Different values even for equal-width operands. This detects swapped roles.
            offset = rng.randrange(1, len(a))
            b = a[offset:] + a[:offset]
            choices.append((a, b))
        for i in range(cfg["per_degree"]):
            for left, right, v, order in itertools.product(
                choices, choices, cfg["variables"], cfg["orders"]
            ):
                a, b = left[0][i], right[1][i]
                power = f"{v}**{n}"
                term = f"{power}*{a}" if order in ("commute", "both") else f"{a}*{power}"
                source = f"{b}+{term}" if order in ("reorder", "both") else f"{term}+{b}"
                rows.append(Probe(f"diff {source}", v, order, a, n, b, f"{a * n}*{v}**{n - 1}"))
    return rows


def freeze(seed):
    cfg = configuration()
    rows = probes(seed, cfg)
    if len({r.prompt for r in rows}) != len(rows) or any(r.a == r.b for r in rows):
        raise ValueError("duplicate or ambiguous width probe")
    return {
        "version": cfg["study"],
        "config_sha256": sha(cfg),
        "seed_sha256": sha(seed),
        "rows": len(rows),
        "printed_targets": len({r.answer for r in rows}),
        "canonical_targets": len({(r.a * r.n, r.n - 1) for r in rows}),
        "sha256": fingerprint(rows),
    }


def release(path):
    seed = int(path.read_text())
    if freeze(seed) != json.loads(FREEZE.read_text()):
        raise ValueError("changed width challenge")
    return probes(seed, configuration())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seed", type=Path)
    p.add_argument("--create", action="store_true")
    args = p.parse_args()
    if args.create:
        if FREEZE.exists():
            p.error("refuse to change the committed challenge")
        key = secrets.randbits(128)
        record = freeze(key)
        with args.seed.open("x") as f:
            f.write(str(key))
        write(FREEZE, record)
    else:
        print(len(release(args.seed)), "probes verified")
