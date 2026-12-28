"""Small public commitments, regenerable local datasets, separate roles and fixed schedules."""

import random
import shutil
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

import torch

from ..composition.design import STAGES
from ..composition.train import Run as TrainingRun
from ..generalization.partition import sha
from ..geometry.records import locked, publish, read, require_hash
from ..geometry.tasks import memory_check
from ..training import Settings

STUDIES = ("programs", "laws", "signals", "metrics", "search", "reach", "response", "routes")
ROLES = ("development", "banks", "test", "reference")
ARCHIVE = Path("results/autonomy")


def check_disk(root):
    free = shutil.disk_usage(root).free
    if free < 2 * 1024**3:
        raise OSError("need at least 2 GiB free for this study")
    return free


@dataclass(frozen=True)
class Study:
    name: str
    root: Path

    def __post_init__(self):
        if self.name not in STUDIES:
            raise ValueError("unknown study")

    @property
    def archive(self):
        return ARCHIVE / self.name

    @property
    def index(self):
        return read(self.archive / "design/index.json")

    def module(self, suffix=""):
        return import_module(f".{self.name}{suffix}", __package__)

    def configuration(self, registering=False):
        plan = read(Path("configs") / f"autonomy_{self.name}.json")
        if not registering:
            require_hash(plan, self.index["config_sha256"], "registered specification")
        seeds = [s for spec in plan["stages"].values() for s in spec["seeds"]]
        if (
            plan["study"] != self.name
            or plan["training"]["device"] != "cpu"
            or plan["training"]["schedule"] != "constant"
            or set(plan["stages"]) != set(STAGES)
            or len(seeds) != len(set(seeds))
            or min(seeds) < 1
        ):
            raise ValueError("invalid study settings")
        return plan

    def generate(self, registering=False):
        """Generate once outside the trainer. Reject any change, including the audit."""
        torch.set_num_threads(1)
        plan = self.configuration(registering)
        records, audit = self.module("_data").design(plan)
        if set(records) != {f"{s}_{r}" for s in STAGES for r in ROLES}:
            raise ValueError("missing role or stage")
        index = {
            "config_sha256": sha(plan),
            "records": {k: sha(v) for k, v in records.items()},
            "audit": audit,
        }
        if not registering:
            require_hash(index, sha(self.index), "reconstructed design")
        folder = self.root / "design"
        folder.mkdir(parents=True, exist_ok=False)
        check_disk(folder)
        for key, data in records.items():
            publish(folder / f"{key}.json.gz", data)
        publish(folder / "index.json", index)
        memory_check()
        return index

    def data(self, stage, role):
        if stage not in STAGES or role not in ROLES:
            raise ValueError("unknown stage or role")
        folder = self.root / "design"
        if stage == "smoke" and not folder.exists():
            folder = self.archive / "design"
        require_hash(read(folder / "index.json"), sha(self.index), "study design")
        return locked(f"{stage}_{role}", folder)


class Run(TrainingRun):
    """Reuse the composition adapter, optimizer loop, audit and inference lock unchanged."""

    def __init__(self, study, stage):
        torch.set_num_threads(1)
        self.study, self.stage = study, stage
        plan = self.plan = study.configuration()
        self.adapter = study.module()
        self.development = study.data(stage, "development")
        self.banks = study.data(stage, "banks")
        seeds = plan["stages"][stage]["seeds"]
        names = self.adapter.names(plan, stage)
        if (
            not names
            or len(set(names)) != len(names)
            or any(not n.isidentifier() or not n.isascii() for n in names)
            or set(self.banks) != set(map(str, seeds))
        ):
            raise ValueError("invalid grid")
        self.cells = [
            (n, s)
            for s in seeds
            for n in random.Random(f"autonomy-{s}").sample(names, len(names))
        ]
        self.schedule = {
            "stage": stage,
            "config_sha256": sha(plan),
            "design_sha256": sha(study.index),
            "development_sha256": sha(self.development),
            "banks_sha256": sha(self.banks),
            "cells": [list(c) for c in self.cells],
            "prefixes": {},
        }
        self.digest = sha(self.schedule)

    def task(self, root, name, seed):
        check_disk(self.study.root)
        base = super().task(root, name, seed)
        adapter = getattr(self.adapter, "instrument", None)
        if adapter is None:
            return base
        return adapter(base.path, self, name, seed, base.work)


def settings(plan, stage, seed, **changes):
    options = plan["training"].copy()
    if stage == "smoke":
        options.update(steps=plan["stages"][stage]["steps"], validate_every=2)
    return Settings(seed=seed, **(options | changes))


def matched(records, members, fields):
    """Check paired budgets/initialization only within genuine like-for-like contrasts."""
    for seed in {r["seed"] for r in records}:
        rows = [r for r in records if r["seed"] == seed and r["name"] in members]
        if len(rows) != len(members) or {r["name"] for r in rows} != set(members):
            raise ValueError("incomplete pairing")
        for key in fields:
            if len({sha(r[key]) for r in rows}) != 1:
                raise ValueError(f"unmatched {key} for {members}")


def epochs(count, batch, steps, seed):
    """Deterministic passes. Each example appears once per complete epoch."""
    if not count or count % batch:
        raise ValueError("need complete batches")
    rng = random.Random(f"practice-{seed}")
    result = []
    while len(result) < steps:
        order = rng.sample(range(count), count)
        result.extend(order[i : i + batch] for i in range(0, count, batch))
    return result[:steps]
