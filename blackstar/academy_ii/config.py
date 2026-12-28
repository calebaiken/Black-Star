"""Registered settings and the CPU-only training grid. No evaluation data imports."""

import hashlib
import json
from pathlib import Path

from . import VERSION

RECORDS = Path("results/academy_ii")
CONFIG = Path("configs/academy_ii.json")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def settings():
    cfg = read(CONFIG)
    raw = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()
    if (
        cfg["version"] != VERSION
        or hashlib.sha256(raw).hexdigest() != read(RECORDS / "budget.json")["config_sha256"]
    ):
        raise ValueError("registered configuration has changed")
    return cfg


def methods(cfg):
    return (
        [f"{a}_{b}" for a in cfg["architectures"] for b in cfg["order"]]
        + [f"small_{b}" for b in cfg["small_controls"]]
        + cfg["readers"]
        + cfg["operations"]
    )


def grid(cfg):
    return [(m, s) for s in cfg["seeds"] for m in methods(cfg)]
