"""Reproduce decision weights with the first measured CPU labels, without saved weights."""

import argparse
from pathlib import Path

import torch

from ..discovery import storage
from ..geometry.records import publish, read
from .evaluation import infer, inputs, settings
from .experiment import TASKS
from .state import observe
from .training import ARMS, AUX, fit


def repeat(root: Path):
    cfg = read(root / "fit.json")
    confirm = (root / "confirmation.json.gz").exists()
    banks, _, _, train, dev, cal = inputs(root, cfg["profile"], confirm, cfg["auxiliary"])
    checks = {}
    for d in TASKS:
        splits = ("development", "confirmation") if confirm else ("development",)
        stored = {}
        for split in splits:
            predictions = read(root / f"{d}-{split}-predictions.json.gz")
            stored[split] = {(r["arm"], r["seed"]): r for r in predictions}
        count = decisions = 0
        variants = (*ARMS, *AUX) if d == "clock" and cfg["auxiliary"] else ARMS
        for seed in cfg["seeds"]:
            for arm in variants:
                db = storage.database(":memory:")
                try:
                    args = (db, train, dev, d, arm, seed, cfg["updates"], cfg["width"])
                    if arm == "metis":
                        fit(*args, stop=max(1, cfg["updates"] // 3))
                    model, receipts = fit(*args)
                finally:
                    db.close()
                count += 1
                for split in splits:
                    original = stored[split][arm, seed]
                    if [m["weights"] for m in receipts] != [
                        m["weights"] for m in original["fit"]
                    ]:
                        raise ValueError(f"changed tensors for {d}/{arm}/{seed}")
                    if (
                        arm == "metis"
                        and settings(model, dev[d], cal[d], d) != original["options"]
                    ):
                        raise ValueError("changed calibration or threshold")
                    for case, record in zip(banks[d][split], original["records"], strict=True):
                        i, p, c = infer(model, observe(case[0]), arm, {})
                        if (TASKS[d].ACTIONS[i], p, c) != (
                            record["action"],
                            record["p"],
                            record["cost"],
                        ):
                            raise ValueError(f"changed decision for {d}/{arm}/{seed}")
                        decisions += 1
        checks[d] = {"fits": count, "decisions": decisions}
        print(d, checks[d], flush=True)
    return checks


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    publish(args.output, repeat(args.root))
