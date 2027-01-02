"""Registered splits, cost accounting and exhaustive measurements. No router imports."""

from dataclasses import asdict, dataclass
from time import process_time

import numpy as np
import psutil
import torch

from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..geometry.records import publish, read
from . import physics, proofs

TASKS = {"proof": proofs, "clock": physics}
PROCESS = psutil.Process()


@dataclass(frozen=True)
class Profile:
    train: int
    development: int
    calibration: int
    confirmation: int
    lessons: int
    fits: int
    updates: int
    seeds: tuple[int, ...]


PROFILES = {
    "smoke": Profile(8, 4, 4, 0, 16, 5, 6, (613,)),
    "pilot": Profile(56, 20, 16, 0, 160, 300, 100, (613, 887)),
    "qualification": Profile(112, 32, 24, 48, 160, 300, 100, (613, 887, 991, 1031, 1093)),
}


def rss():
    return PROCESS.memory_info().rss / 2**20


def prepare(domain, profile, confirm=False):
    cfg = PROFILES[profile]
    names = ["train", "development", "calibration"]
    if confirm:
        if not cfg.confirmation:
            raise ValueError("confirmation is qualification-only")
        names.append("confirmation")
    # Pilot is a prefix of each qualification development block.
    full = PROFILES["qualification"] if profile == "pilot" else cfg
    task = TASKS[domain]
    bank, lessons = task.bank({k: getattr(full, k) for k in names}, cfg.lessons)
    start = process_time()
    models = task.specialists(lessons, cfg.fits)
    receipt = {
        "cpu": process_time() - start,
        "weights": {
            k: digest_weights(v) for k, v in models.items() if isinstance(v, torch.nn.Module)
        },
    }
    return {k: bank[k][: getattr(cfg, k)] for k in names}, models, receipt


def measure(domain, case, action, models):
    start = process_time()
    result = TASKS[domain].execute(case[0], action, models, *case[1:-1])
    cpu = process_time() - start
    if domain == "clock":
        result["cost"] = cpu / (cpu + 0.008)
    return dict(**result, cpu=cpu, rss=rss())


def matrix(domain, rows, models):
    names = TASKS[domain].ACTIONS
    return [
        {
            "key": sha(asdict(row[0])),
            "meta": row[-1],
            "outcomes": {a: measure(domain, row, a, models) for a in names},
        }
        for row in rows
    ]


def summary(domain, records, fixed=None):
    names = TASKS[domain].ACTIONS
    values = [[r["outcomes"][a] for a in names] for r in records]
    if any(type(v["success"]) is not bool for row in values for v in row):
        raise ValueError("incomplete outcome matrix")
    y = np.array([[v["success"] for v in row] for row in values], dtype=int)
    rates = y.mean(0)
    best = names[rates.argmax()] if fixed is None else fixed
    oracle = float(y.max(1).mean())
    billed = np.array([[v["cpu"] for v in row] for row in values])
    cost = {}
    for k in ("cpu", "calls", "expansions", "candidates", "rss"):
        a = np.array([[v[k] for v in row] for row in values])
        cost[k] = {
            "mean": a.mean(0).tolist(),
            "quantiles": np.quantile(a, [0.1, 0.5, 0.9], axis=0).tolist(),
        }
    return {
        "n": len(records),
        "actions": list(names),
        "fixed": best,
        "cheapest": names[billed.mean(0).argmin()],
        "success": rates.tolist(),
        "oracle": oracle,
        "headroom": float(oracle - rates[names.index(best)]),
        "unique": (y * (y.sum(1) == 1)[:, None]).sum(0).tolist(),
        "agreement": (y[:, :, None] == y[:, None, :]).mean(0).tolist(),
        "rescue": (y.T @ (1 - y) / len(y)).tolist(),
        "cpu": float(billed.sum()),
        "cost": cost,
    }


def diagnose(root, profile, confirm=False):
    root.mkdir(parents=True, exist_ok=True)
    for domain in TASKS:
        bank, models, receipt = prepare(domain, profile, confirm)
        path = root / f"{domain}-development.json.gz"
        if not path.exists():
            if confirm:
                raise ValueError("measure development first")
            data = {k: matrix(domain, rows, models) for k, rows in bank.items()}
            publish(path, {"profile": profile, "specialists": receipt, "data": data})
        frozen = read(path)
        if (
            frozen["profile"] != profile
            or frozen["specialists"]["weights"] != receipt["weights"]
        ):
            raise ValueError("wrong profile or specialists")
        data = frozen["data"]
        fixed = summary(domain, data["development"])["fixed"]
        if confirm:
            path = root / f"{domain}-confirmation.json.gz"
            if not path.exists():
                publish(path, matrix(domain, bank["confirmation"], models))
            data = {"confirmation": read(path)}
        for split, rows in data.items():
            if [r["key"] for r in rows] != [sha(asdict(c[0])) for c in bank[split]]:
                raise ValueError("changed inputs")
            result = summary(domain, rows, fixed)
            path = root / f"{domain}-{split}-summary.json"
            if not path.exists():
                publish(path, result)
            print(
                domain,
                split,
                fixed,
                result["success"],
                result["oracle"],
                result["headroom"],
                result["cpu"],
                flush=True,
            )
