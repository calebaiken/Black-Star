"""Verify every paired exposure and checkpoint before evaluation. Export compact fit records."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..training import load
from .design import steps
from .records import configuration, publish, read, require_hash
from .tasks import GeometryTask, build, conditions, memory_check, schedule, verify_metadata
from .train import check_training, checkpoint_steps, restore


def cpu_budgets(plan, training):
    """Only pilot process times, never test scores, enter the prefix rule."""
    costs = defaultdict(list)
    for entry in training.values():
        task = entry["meta"]["task"]
        if task["stage"] != "pilot" or entry["update_cpu_s"] <= 0:
            raise ValueError("requires positive pilot costs")
        costs[task["name"]].append(entry["update_cpu_s"])
    if any(len(v) != len(plan["study"]["pilot"]["seeds"]) for v in costs.values()):
        raise ValueError("incomplete timing cells")
    medians = {name: median(v) for name, v in costs.items()}
    n = steps(plan, "pilot")
    budgets = {}
    choice = {}
    for s, arms in conditions(plan).items():
        keys = [f"{s}_{arm}" for arm in arms]
        budgets[s] = min(medians[k] for k in keys)
        for k in keys:
            choice[k] = max(1, min(n, round(n * budgets[s] / medians[k])))
    return {
        "plan_sha256": sha(plan),
        "median_cpu_s": medians,
        "target_s": budgets,
        "steps": choice,
    }


def audit_cell(directory: Path, plan, stage, name, seed):
    record = read(directory / "fit.json")
    meta = record["meta"]
    verify_metadata(meta, plan, stage, name, seed)
    task = GeometryTask(directory, plan, stage, name, seed)
    torch.manual_seed(seed)
    task.metadata["initial_sha256"] = digest_weights(build(plan, name).double())
    if (
        meta["task"] != task.metadata
        or record["step"] != task.cfg.steps
        or not 500 <= meta["parameters"] <= 10_000
        or not 0 < record["peak_process_bytes"] < 3 * 1024**3
    ):
        raise ValueError("invalid cell specification or resources")
    checks = checkpoint_steps(task.milestones, record["best_step"])
    if checks.keys() != record["checkpoints"].keys():
        raise ValueError("missing checkpoint")
    for label, k in checks.items():
        entry = record["checkpoints"][label]
        net, log = restore(directory / f"{label}.pt", expected=entry["file_sha256"])
        if (
            log["meta"] != meta
            or log["step"] != k
            or entry["step"] != k
            or digest_weights(net) != entry["weights_sha256"]
        ):
            raise ValueError("checkpoint audit failed")
    # The last state also owns the optimizer, RNG, actual exposure and rate history.
    state = load(directory / "last.pt")
    log = state["log"]
    if (
        log != read(directory / "history.json")
        or check_training(log, task) != record["audit"]
        or record["best_step"] != log["best_step"]
        or log["seconds"] != record["fit_elapsed_s"]
        or record["curve"]
        != [[v["step"], v["validation"]["loss"]] for v in log["history"] if "validation" in v]
        or state["scheduler"]["last_epoch"] != task.cfg.steps
        or not all(
            int(item["step"]) == task.cfg.steps for item in state["optimizer"]["state"].values()
        )
    ):
        raise ValueError("optimizer or history mismatch")
    if (
        any(x <= 0 for x in log["update_ns"])
        or sum(log["update_ns"]) * 1e-9 != record["update_cpu_s"]
        or {key: sum(log["update_ns"][:k]) * 1e-9 for key, k in task.milestones.items()}
        != record["snapshot_cpu_s"]
    ):
        raise ValueError("invalid CPU timing trace")
    return record


def check_pairs(training):
    pair_keys = (
        {"mlp", "augmented"},
        {"data", "phase", "balance"},
        {"equivariant", "potential"},
        {"symplectic", "symplectic_phase"},
        {"action", "action_phase"},
    )
    exposure = defaultdict(set)
    starts = defaultdict(set)
    for record in training.values():
        task = record["meta"]["task"]
        key, method = task["name"].split("_", 1)
        hashes = tuple(
            record["audit"][k]
            for k in (
                "presentations",
                "supervised_coordinates",
                "exposure_sha256",
                "order_sha256",
                "lr_sha256",
            )
        )
        exposure[(key, task["seed"])].add((task["labels_sha256"], task["bank_sha256"], *hashes))
        for i, family in enumerate(pair_keys):
            if method in family:
                starts[(key, task["seed"], i)].add(task["initial_sha256"])
    if any(len(s) != 1 for s in [*starts.values(), *exposure.values()]):
        raise ValueError("unpaired initialization, labels, batches or learning rates")
    return len(exposure)


def seal(root: Path, destination: Path):
    torch.set_num_threads(1)
    if destination.exists():
        raise FileExistsError(destination)
    plan = configuration()
    study = read(root / "plan.json")
    stage = study["stage"]
    if study != schedule(stage):
        raise ValueError("invalid registered schedule")
    finished = read(root / "finished.json")
    if finished["fits"] != len(study["cells"]):
        raise ValueError("incomplete grid")
    training = {}
    for name, seed in study["cells"]:
        key = f"{name}-{seed}"
        training[key] = audit_cell(root / key, plan, stage, name, seed)
    paired = check_pairs(training)
    budget = cpu_budgets(plan, training) if stage == "pilot" else None
    lock = {
        "stage": stage,
        "schedule_sha256": sha(study),
        "fits": len(training),
        "training_sha256": sha(training),
        "paired_system_seeds": paired,
        "updates": sum(t["step"] for t in training.values()),
        "cpu_update_s": sum(t["update_cpu_s"] for t in training.values()),
        "fit_elapsed_s": sum(t["fit_elapsed_s"] for t in training.values()),
        "worker_peak_bytes": max(t["peak_process_bytes"] for t in training.values()),
        "checkpoints": sum(len(t["checkpoints"]) for t in training.values()),
        "finished": finished,
        "audit_peak_bytes": memory_check(),
    }
    if budget is not None:
        publish(destination / "budget.json", budget)
        lock["compute_sha256"] = sha(budget)
    publish(destination / "training.json.gz", training)
    publish(destination / "lock.json", lock)
    print(stage, lock, flush=True)


def sealed(source: Path, root: Path | None = None):
    lock = read(source / "lock.json")
    stage = lock["stage"]
    run = schedule(stage)
    require_hash(run, lock["schedule_sha256"], "schedule")
    training = read(source / "training.json.gz")
    require_hash(training, lock["training_sha256"], "training records")
    expected = {f"{name}-{seed}" for name, seed in run["cells"]}
    if set(training) != expected or len(training) != lock["fits"]:
        raise ValueError("incomplete training lock")
    if root is not None:
        if read(root / "plan.json") != run:
            raise ValueError("wrong root")
        for key, cell in training.items():
            if read(root / key / "fit.json") != cell:
                raise ValueError("changed fit record")
            for label, info in cell["checkpoints"].items():
                if file_sha(root / key / f"{label}.pt") != info["file_sha256"]:
                    raise ValueError("checkpoint hash mismatch")
    return stage, training


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    seal(a.root, a.destination)
