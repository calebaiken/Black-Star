"""Study registration, exposure banks and separately committed inference inputs and labels."""

import argparse
import random
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path

from ..composition.design import STAGES
from ..generalization.partition import sha
from ..geometry.records import locked, publish, read, require_hash

STUDIES = ("harmonic", "transfer", "trees")
ARMS = ("base", "joint", "observable", "detached", "shuffled", "stop", "short")
PILOT = ("light", "heavy")


@dataclass(frozen=True)
class Study:
    name: str

    def __post_init__(self):
        if self.name not in STUDIES:
            raise ValueError("unknown JEPA experiment")

    @property
    def root(self):
        return Path("results/jepa") / self.name

    def plan(self, creating=False):
        plan = read(Path(f"configs/jepa_{self.name}.json"))
        if not creating:
            require_hash(
                plan, read(self.root / "design/index.json")["config_sha256"], "study settings"
            )
        seeds = [s for spec in plan["stages"].values() for s in spec["seeds"]]
        if (
            plan["study"] != self.name
            or plan["threads"] != 1
            or plan["training"]["device"] != "cpu"
            or set(plan["stages"]) != set(STAGES)
            or len(set(seeds)) != len(seeds)
        ):
            raise ValueError("invalid registration")
        return plan

    def data(self, stage, part):
        if stage not in STAGES or part not in ("development", "banks", "inputs", "reference"):
            raise ValueError("unknown stage or role")
        return locked(f"{stage}_{part}", self.root / "design")

    def freeze(self, path: Path):
        plan = self.plan(creating=True)
        design = import_module(f".{self.name}_data", __package__).design
        records, audit = design(plan)
        keys = {
            f"{stage}_{part}"
            for stage in STAGES
            for part in ("development", "banks", "inputs", "reference")
        }
        if set(records) != keys:
            raise ValueError("incomplete design")
        index = {
            "config_sha256": sha(plan),
            "records": {k: sha(v) for k, v in records.items()},
            "audit": audit,
        }
        path.mkdir(parents=True, exist_ok=False)
        for key, value in records.items():
            publish(path / f"{key}.json.gz", value)
        publish(path / "index.json", index)
        return index


def derangement(keys, rng):
    """Do not shuffle an example onto a different view of the same group."""
    for _ in range(256):
        order = rng.sample(range(len(keys)), len(keys))
        if all(keys[i] != keys[j] for i, j in enumerate(order)):
            return order
    raise ValueError("cannot derange these groups")


def banks(plan, stage, groups):
    """Whole shuffled passes. The negative control never changes the exposure RNG."""
    cfg = plan["stages"][stage]
    n, b = cfg["train"], plan["training"]["batch"]
    if n != len(groups) or n % b or b < 2:
        raise ValueError("need complete batches and one group key per example")
    steps = cfg.get("steps", plan["training"]["steps"])
    result = {}
    for seed in cfg["seeds"]:
        rng = random.Random(f"jepa-exposure-{seed}")
        other = random.Random(f"jepa-negative-{seed}")
        batches = []
        while len(batches) < steps:
            order = rng.sample(range(n), n)
            batches.extend(order[i : i + b] for i in range(0, n, b))
        batches = batches[:steps]
        result[str(seed)] = {
            "order": batches,
            "shuffle": [derangement([groups[i] for i in batch], other) for batch in batches],
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(sha(Study(args.study).freeze(args.directory)))
