"""Run a geometry smoke, pilot or confirmation sweep on one CPU thread."""

import argparse
import math
import re
import time
import uuid
from collections import Counter
from pathlib import Path

import torch

from ..academy_ii.sweep import run_grid
from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..training import fit, load
from .design import STAGES
from .records import configuration, publish, read
from .tasks import GeometryTask, build, memory_check, schedule, verify_metadata


def restore(path: Path, *, expected: str | None = None):
    """Restore trusted local state. For a locked fit verify file bytes before loading."""
    if expected is not None and file_sha(path) != expected:
        raise ValueError("changed checkpoint")
    state = load(path)
    log = state.get("log", state)
    meta = log["meta"]
    task = meta["task"]
    plan = configuration()
    verify_metadata(meta, plan, task["stage"], task["name"], task["seed"])
    model = build(plan, task["name"]).double()
    if sum(p.numel() for p in model.parameters()) != meta["parameters"]:
        raise ValueError("wrong parameter count")
    model.load_state_dict(state["model"])
    if not all(p.isfinite().all() for p in model.parameters()):
        raise ValueError("nonfinite model")
    return model.eval(), log


def check_training(log, task):
    cfg = task.cfg
    if (
        log["step"] != cfg.steps
        or len(log["history"]) != cfg.steps
        or log["ordered"] != [sha(row) for row in task.bank]
        or len(log["update_ns"]) != cfg.steps
    ):
        raise ValueError("incorrect update history or order")
    counts = Counter(str(i) for row in task.bank for i in row[task.track])
    labels = sum(
        cfg.batch * 2 * (row["n"] if task.track == "graph" else task.options["segment"])
        for row in task.bank
    )
    if log["exposure"] != counts or log["tokens"] != labels:
        raise ValueError("incorrect exposure")
    for i, row in enumerate(log["history"], 1):
        if (
            row["step"] != i
            or row["lr"] != cfg.lr
            or not math.isfinite(row["train_loss"])
            or not math.isfinite(row["gradient"])
        ):
            raise ValueError("training trace failed audit")
    return {
        "presentations": sum(counts.values()),
        "supervised_coordinates": labels,
        "exposure_sha256": sha(counts),
        "order_sha256": sha(log["ordered"]),
        "history_sha256": sha(log["history"]),
        "lr_sha256": sha([r["lr"] for r in log["history"]]),
    }


def checkpoint_steps(milestones: dict, best_step: int):
    final = milestones["last"]
    files = {f"step_{n}": n for n in milestones.values() if n < final}
    return {**files, "best": best_step, "last": final}


def preemption(directory: Path, resume: bool):
    if not directory.exists():
        if resume:
            raise FileNotFoundError("no interrupted cell")
        return False
    if not resume or (directory / "fit.json").exists():
        raise FileExistsError(directory)
    if (directory / "last.pt").exists():
        return True
    # An interruption before the first validation has no restart state.
    # Retain the fragments and replay from the same initialization and bank.
    if any(
        not f.is_file() or not re.fullmatch(r"(step_\d+|best|last)\.(tmp|pt)", f.name)
        for f in directory.iterdir()
    ):
        raise ValueError("unexpected files in incomplete cell")
    directory.rename(
        directory.with_name(directory.name + f".interrupted-{uuid.uuid4().hex[:10]}")
    )
    return False


def run_fit(directory: Path, stage: str, name: str, seed: int, *, resume=False, stop_at=None):
    plan = configuration()
    torch.set_num_threads(plan["threads"])
    start = time.perf_counter()
    task = GeometryTask(directory, plan, stage, name, seed)
    if stop_at is not None and not 1 <= stop_at < task.cfg.steps:
        raise ValueError("invalid stop point")
    restart = preemption(directory, resume)

    def factory():
        model = build(plan, name).double()
        task.metadata["initial_sha256"] = digest_weights(model)
        return model

    log = fit(factory, task, task.cfg, directory, resume=restart, stop_at=stop_at)
    if log["step"] != task.cfg.steps:
        return log
    audit = check_training(log, task)
    # A power loss just after the atomic final checkpoint can leave a stale secondary log.
    history = directory / "history.json"
    if not history.exists() or read(history) != log:
        import json

        temp = directory / "history.tmp"
        temp.write_text(json.dumps(log, indent=2) + "\n")
        temp.replace(history)
    entries = {}
    for label, k in checkpoint_steps(task.milestones, log["best_step"]).items():
        path = directory / f"{label}.pt"
        checksum = file_sha(path)
        net, record = restore(path, expected=checksum)
        if record["step"] != k or record["meta"] != log["meta"]:
            raise ValueError("stale checkpoint")
        if label == "last":
            with torch.no_grad():
                check = task.validate(net)
            if check != log["history"][-1]["validation"]:
                raise ValueError("restored validation differs")
        entries[label] = {
            "step": k,
            "file_sha256": checksum,
            "weights_sha256": digest_weights(net),
        }
    result = {
        "step": log["step"],
        "best_step": log["best_step"],
        "meta": log["meta"],
        "audit": audit,
        "checkpoints": entries,
        "update_cpu_s": sum(log["update_ns"]) * 1e-9,
        "snapshot_cpu_s": {
            tag: sum(log["update_ns"][:k]) * 1e-9 for tag, k in task.milestones.items()
        },
        "fit_elapsed_s": log["seconds"],
        "last_invocation_s": time.perf_counter() - start,
        "peak_process_bytes": memory_check(),
        "resumed": resume,
        "curve": [
            [e["step"], e["validation"]["loss"]] for e in log["history"] if "validation" in e
        ],
    }
    publish(directory / "fit.json", result)
    print(
        stage,
        name,
        seed,
        log["step"],
        round(result["update_cpu_s"], 4),
        "s CPU",
        result["peak_process_bytes"],
        flush=True,
    )
    return result


def sweep(directory: Path, stage: str, resume: bool = False):
    config = schedule(stage)
    if stage != "smoke":
        return run_grid(
            directory,
            resume,
            config,
            config["cells"],
            "blackstar.geometry.train",
            publish=publish,
        )
    # Skip 35 interpreter startups for the quick check. Memory high-water mark is shared.
    if resume:
        raise ValueError("use a fresh smoke directory")
    directory.mkdir(parents=True, exist_ok=False)
    publish(directory / "plan.json", config)
    start = time.perf_counter()
    for name, seed in config["cells"]:
        run_fit(directory / f"{name}-{seed}", stage, name, seed)
    publish(
        directory / "finished.json",
        {
            "elapsed_this_invocation": time.perf_counter() - start,
            "fits": len(config["cells"]),
            "skipped": [],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=STAGES)
    group.add_argument("--method")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.stage is not None:
        sweep(args.directory, args.stage, args.resume)
        return
    plan = read(args.directory.parent / "plan.json")
    stage = plan["stage"]
    if (
        plan != schedule(stage)
        or [args.method, args.seed] not in plan["cells"]
        or args.directory.name != f"{args.method}-{args.seed}"
    ):
        raise ValueError("worker and registered plan mismatch")
    run_fit(args.directory, stage, args.method, args.seed, resume=args.resume)


if __name__ == "__main__":
    main()
