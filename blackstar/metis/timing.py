"""Exploratory interleaved timing check. Same trained policies, two opposite execution orders."""

import argparse
import sys
from pathlib import Path
from random import Random
from time import process_time

import numpy as np
import torch

from ..discovery import storage
from ..geometry.records import publish, read
from .analysis import grouped, interval
from .controls import control, grow
from .evaluation import infer, inputs
from .experiment import PROCESS, TASKS, measure, summary
from .state import ACTIONS, observe
from .training import fit


def peak():
    if sys.platform == "win32":
        return PROCESS.memory_info().peak_wset / 2**20
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (
        2**20 if sys.platform == "darwin" else 1024
    )


def repeat(root):
    cfg = read(root / "fit.json")
    banks, specialists, labels, train, dev, _ = inputs(
        root, "qualification", True, cfg["auxiliary"]
    )
    results = {}
    db = storage.database(root / "routers.sqlite")
    try:
        for domain in TASKS:
            tree = grow(train[domain].x.numpy(), train[domain].y.numpy())
            fixed = summary(domain, labels[domain]["development"])["fixed"]
            predictions = read(root / f"{domain}-confirmation-predictions.json.gz")
            records = []
            groups = [c[-1]["group"] for c in banks[domain]["confirmation"]]
            for seed in cfg["seeds"]:
                model, _ = fit(
                    db, train, dev, domain, "metis", seed, cfg["updates"], require=True
                )
                rng = Random(seed)
                expected = next(
                    r for r in predictions if r["arm"] == "metis" and r["seed"] == seed
                )
                for i, case in enumerate(banks[domain]["confirmation"]):
                    order = ["fixed", "metis", "tree"]
                    rng.shuffle(order)
                    record = {}
                    for arm in order + order[::-1]:
                        start = process_time()
                        if arm == "fixed":
                            action = fixed
                        elif arm == "metis":
                            action = ACTIONS[domain][infer(model, observe(case[0]), arm, {})[0]]
                        else:
                            action = ACTIONS[domain][
                                control(arm, observe(case[0]), train[domain], tree, rng)
                            ]
                        routing = process_time() - start
                        if arm == "metis" and action != expected["records"][i]["action"]:
                            raise ValueError("timing policy mismatch")
                        out = measure(domain, case, action, specialists[domain])
                        record.setdefault(arm, []).append(
                            [routing, routing + out["cpu"], out["success"]]
                        )
                    records.append(record)

            def array(name, records=records):
                return np.array([r[name] for r in records]).mean(1)

            table = {}
            for arm in ("fixed", "metis", "tree"):
                routing, total, hits = array(arm).mean(0)
                table[arm] = {"router": routing, "cpu": total, "per_pass": total / hits}
            table["saved"] = interval(
                grouped(
                    (array("fixed")[:, 1] - array("metis")[:, 1]).reshape(-1, len(groups)),
                    groups,
                )
            )
            print(domain, table, flush=True)
            results[domain] = {"summary": table, "samples": records}
    finally:
        db.close()
    results["peak_mib"] = peak()
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    publish(args.output, repeat(args.root))
