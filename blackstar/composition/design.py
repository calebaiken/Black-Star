"""Publish separate development and evaluation commitments for a registered CPU study."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from ..generalization.partition import sha
from ..geometry.records import locked, publish, read, require_hash

STAGES = ("smoke", "pilot", "confirm")
STUDIES = ("algebra", "physics", "proof", "locality", "restoring")


@dataclass(frozen=True)
class Study:
    name: str

    def __post_init__(self):
        if self.name not in STUDIES:
            raise ValueError("unknown study")

    @property
    def root(self):
        return Path("results/composition") / self.name

    @property
    def design(self):
        return self.root / "design"

    def configuration(self, *, creating=False):
        plan = read(Path(f"configs/composition_{self.name}.json"))
        if not creating:
            require_hash(plan, read(self.design / "index.json")["config_sha256"], "plan")
        if (
            plan["study"] != self.name
            or plan["threads"] != 1
            or set(plan["stages"]) != set(STAGES)
            or len({i for c in plan["stages"].values() for i in c["seeds"]})
            != sum(len(c["seeds"]) for c in plan["stages"].values())
        ):
            raise ValueError("invalid plan or repeated seeds")
        return plan

    def data(self, stage, part):
        if stage not in STAGES or part not in ("development", "banks", "test"):
            raise ValueError("invalid data role")
        return locked(f"{stage}_{part}", self.design)

    def freeze(self, destination: Path):
        plan = self.configuration(creating=True)
        if self.name == "algebra":
            from .algebra_data import design

            records, audit = design(plan, read(self.root / "prior.json.gz"))
        elif self.name == "physics":
            from .physics_reference import design

            records, audit = design(plan)
        elif self.name == "proof":
            from .proof_data import design

            records, audit = design(plan)
        elif self.name == "locality":
            from .locality_data import design

            records, audit = design(plan)
        elif self.name == "restoring":
            from .restoring_data import design

            records, audit = design(plan)
        else:
            raise ValueError("no generator")
        destination.mkdir(exist_ok=False, parents=True)
        for key, value in records.items():
            publish(destination / f"{key}.json.gz", value)
        index = {
            "config_sha256": sha(plan),
            "records": {k: sha(v) for k, v in records.items()},
            "audit": audit,
        }
        publish(destination / "index.json", index)
        return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    index = Study(args.study).freeze(args.output)
    print(sha(index))
