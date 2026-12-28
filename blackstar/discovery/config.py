"""Finite study profiles. Sampling and optimizer state are independent of output location."""

import json
import math
from importlib.resources import files
from pathlib import Path

PROFILES = ("smoke", "pilot", "qualification", "extended")
DEFAULTS = {
    "threads": 2,
    "memory_limit": 2560,
    "max_runtime": 43200,
    "batch": 16,
    "width": 64,
    "max_nodes": 256,
    "max_degree": 192,
    "max_bits": 512,
    "symbolic_seconds": 3,
    "max_cache": 2048,
    "fit_cpu_seconds": 180,
    "checkpoint_every": 32,
    "workers": 0,
}
BOUNDS = {
    "threads": (1, 8),
    "memory_limit": (32, 8192),
    "max_runtime": (0.01, 86400),
    "batch": (1, 32),
    "width": (8, 128),
    "max_nodes": (1, 2048),
    "max_degree": (1, 512),
    "max_bits": (1, 512),
    "symbolic_seconds": (0.001, 120),
    "max_cache": (16, 8192),
    "fit_cpu_seconds": (0.01, 3600),
    "checkpoint_every": (1, 128),
    "steps": (2, 4096),
    "candidate_budget": (1, 1024),
    "parents": (2, 48),
    "per_family": (1, 8),
}


def config(profile="smoke", path=None, overrides=None):
    src = Path(path) if path else files(__package__).joinpath(f"profiles/{profile}.json")
    cfg = {**DEFAULTS, **json.loads(src.read_text()), **(overrides or {})}
    if set(cfg) != set(DEFAULTS) | {
        "profile",
        "seeds",
        "steps",
        "candidate_budget",
        "parents",
        "per_family",
    }:
        raise ValueError("unknown or missing discovery setting")
    if cfg["profile"] not in PROFILES or cfg["workers"] != 0:
        raise ValueError("invalid profile or worker count")
    for k, (lo, hi) in BOUNDS.items():
        v = cfg[k]
        if (
            type(v)
            not in (
                (float, int)
                if k in ("max_runtime", "symbolic_seconds", "fit_cpu_seconds")
                else (int,)
            )
            or not math.isfinite(v)
            or not lo <= v <= hi
        ):
            raise ValueError(f"invalid {k}, expected {lo} through {hi}")
    if (
        cfg["steps"] % 2
        or not isinstance(cfg["seeds"], list)
        or not 1 <= len(cfg["seeds"]) <= 10
        or len(set(cfg["seeds"])) != len(cfg["seeds"])
        or any(type(s) is not int or not 0 <= s < 2**31 for s in cfg["seeds"])
    ):
        raise ValueError("invalid steps or seeds")
    if 1604 + 4 * cfg["parents"] + cfg["parents"] > cfg["max_cache"]:
        raise ValueError("grammar and training banks exceed cache budget")
    return cfg
