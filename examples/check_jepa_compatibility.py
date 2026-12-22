"""Restore trusted historical checkpoints after checking the published original file hashes."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.composition.design import STUDIES, Study
from blackstar.composition.train import Run, restore
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import read, require_hash
from blackstar.geometry.train import restore as geometric


def audit(root):
    torch.set_num_threads(1)
    report = {}
    for phase in ("pilot", "confirm"):
        for study in ("geometry", *STUDIES):
            directory = root / study if study == "geometry" else root / "composition" / study
            run = Run(Study(study), phase) if study != "geometry" else None
            ledger = run.study.root / phase if run else Path(f"results/geometry/{phase}")
            lock = read(ledger / "lock.json")
            fits = read(ledger / "training.json.gz")
            require_hash(fits, lock["training_sha256"], "historical training ledger")
            rows = fits.items() if not run else [(f"{r['name']}-{r['seed']}", r) for r in fits]
            checked = 0
            for job, record in rows:
                for tag, snapshot in record["checkpoints"].items():
                    path = directory / phase / job / f"{tag}.pt"
                    expected = snapshot["file_sha256"]
                    if run:
                        net, log = restore(run, path, expected, record["name"], record["seed"])
                    else:
                        net, log = geometric(path, expected=expected)
                    if (
                        log["step"] != snapshot["step"]
                        or digest_weights(net) != snapshot["weights_sha256"]
                    ):
                        raise ValueError(f"historical checkpoint changed {job}/{tag}")
                    checked += 1
            if checked != lock["checkpoints"]:
                raise ValueError("incomplete historical coverage")
            report[f"{study}/{phase}"] = {"fits": len(fits), "checkpoints": checked}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(audit(parser.parse_args().archive), indent=2))
