"""Sequential, restartable CPU studies using the Black Star training and checkpoint loop."""

import argparse
import hashlib
import math
import random
import time
from collections import Counter
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..geometry.records import publish, read
from ..geometry.tasks import memory_check
from ..geometry.train import checkpoint_steps, preemption
from ..training import fit, initialize, load, save
from .design import STAGES, STUDIES, Study


def state_digest(obj):
    """Value-based fingerprint, independent of storage addresses and ZIP metadata."""
    digest = hashlib.sha256()

    def visit(x):
        digest.update((type(x).__name__ + ":").encode())
        if isinstance(x, torch.Tensor):
            digest.update(str((str(x.dtype), tuple(x.shape))).encode())
            digest.update(x.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(x, (list, tuple, dict)):
            digest.update(f"{len(x)}[".encode())
            if isinstance(x, dict):
                for k in sorted(x, key=str):
                    visit(k)
                    visit(x[k])
            else:
                for v in x:
                    visit(v)
            digest.update(b"]")
        else:
            digest.update(repr(x).encode())
        digest.update(b";")

    visit(obj)
    return digest.hexdigest()


class Run:
    """A bounded study stage. Only development arrays and schedules are loaded."""

    def __init__(self, study: Study, stage: str):
        self.study, self.stage = study, stage
        plan = self.plan = study.configuration()
        self.adapter = import_module(f".{study.name}_tasks", __package__)
        self.development = study.data(stage, "development")
        self.banks = study.data(stage, "banks")
        seeds = plan["stages"][stage]["seeds"]
        names = self.adapter.names(plan)
        torch.set_num_threads(plan["threads"])
        prefixes = {}
        if stage == "confirm" and hasattr(self.adapter, "budget"):
            pilot = read(study.root / "pilot" / "budget.json")
            if pilot["config_sha256"] != sha(plan):
                raise ValueError("wrong timing plan")
            prefixes = pilot["prefixes"]
        self.cells = [
            (name, seed)
            for seed in seeds
            for name in random.Random(f"fits-{seed}").sample(names, len(names))
        ]
        self.schedule = {
            "stage": stage,
            "version": plan["version"],
            "config_sha256": sha(plan),
            "development_sha256": sha(self.development),
            "banks_sha256": sha(self.banks),
            "cells": [list(c) for c in self.cells],
            "prefixes": prefixes,
        }
        self.digest = sha(self.schedule)

    def task(self, root, name, seed):
        if (name, seed) not in self.cells:
            raise ValueError("unregistered training cell")
        work = self.adapter.task(
            self.plan,
            self.stage,
            name,
            seed,
            self.development,
            self.banks[str(seed)],
            self.schedule["prefixes"],
        )
        return Adapter(root / f"{name}-{seed}", self, name, seed, work)

    def model(self, name, cfg):
        return self.adapter.build(self.plan, name).to(dtype=getattr(torch, cfg.precision))


class Adapter:
    def __init__(self, directory, run, name, seed, work):
        self.path, self.work, self.run = directory, work, run
        self.cfg = work.cfg
        self.bank = work.bank
        if (
            len(self.bank) != self.cfg.steps
            or self.cfg.accumulate != 1
            or self.cfg.device != "cpu"
            or self.cfg.seed != seed
            or self.cfg.schedule != "constant"
            or work.milestones["last"] != self.cfg.steps
            or any(not 1 <= k <= self.cfg.steps for k in work.milestones.values())
            or any(len(batch) != self.cfg.batch for batch in self.bank)
        ):
            raise ValueError("invalid scheduled experiment")
        self.metadata = {
            "run_sha256": run.digest,
            "name": name,
            "seed": seed,
            "order_sha256": sha(self.bank),
            "snapshots": work.milestones,
            "extra": work.extra,
        }

    def factory(self):
        model = self.run.model(self.metadata["name"], self.cfg)
        self.metadata["initial_sha256"] = digest_weights(model)
        return model

    def sample(self, step, cfg, log):
        self.started = time.process_time_ns()
        batch = self.bank[step - 1]
        if log["step"] + 1 != step:
            raise ValueError("minibatch position changed")
        self.step, self.log = step, log
        log.setdefault("batches", []).append(sha(batch))
        for i in batch:
            key = str(i)
            log["exposure"][key] = log["exposure"].get(key, 0) + 1
        return batch

    def loss(self, model, batch):
        return self.work.loss(model, batch, self.step)

    def after_update(self, model):
        if hasattr(self.work, "project"):
            self.work.project(model)
        self.log.setdefault("update_ns", []).append(time.process_time_ns() - self.started)
        if self.step in self.work.milestones.values() and self.step < self.cfg.steps:
            save(
                self.path / f"step_{self.step}.pt",
                {"model": model.state_dict(), "meta": self.log["meta"], "step": self.step},
            )
        if self.step % self.cfg.validate_every == 0:
            memory_check()

    def validate(self, model):
        return self.work.validate(model)

    def audit(self, log):
        cfg = self.cfg
        history = log["history"]
        exposure = Counter(str(i) for batch in self.bank for i in batch)
        labels = sum(self.work.supervised[int(i)] * n for i, n in exposure.items())
        if (
            log["step"] != cfg.steps
            or log["meta"]["settings"] != asdict(cfg)
            or log["meta"]["task"] != self.metadata
            or log["tokens"] != labels
            or log["exposure"] != exposure
            or log["batches"] != [sha(row) for row in self.bank]
            or len(log["update_ns"]) != cfg.steps
            or min(log["update_ns"]) < 0
            or len(history) != cfg.steps
            or any(
                entry["step"] != j
                or entry["lr"] != cfg.lr
                or not all(math.isfinite(entry[k]) for k in ("gradient", "train_loss"))
                for j, entry in enumerate(history, 1)
            )
        ):
            raise ValueError("fitted order, exposure, weights or history changed")
        return {
            **self.metadata,
            "settings": asdict(cfg),
            "parameters": log["meta"]["parameters"],
            "labels": labels,
            "presentations": sum(exposure.values()),
            "exposure_sha256": sha(exposure),
            "history_sha256": sha(history),
            "rates_sha256": sha([r["lr"] for r in history]),
            "batch_multiset_sha256": sha(sorted(self.bank)),
            "curve": [[r["step"], r["validation"]] for r in history if "validation" in r],
            "fit_elapsed_s": log["seconds"],
            "snapshot_cpu_s": {
                tag: sum(log["update_ns"][:k]) * 1e-9 for tag, k in self.work.milestones.items()
            },
        }


def restore(run: Run, path: Path, expected: str, name: str, seed: int):
    """Only trusted local artifacts. Verify committed bytes before tensor deserialization."""
    if file_sha(path) != expected:
        raise ValueError("checkpoint digest changed")
    state = load(path)
    log = state.get("log", state)
    meta = log["meta"]
    spec = meta["task"]
    if (
        (name, seed) not in run.cells
        or spec["run_sha256"] != run.digest
        or spec["name"] != name
        or spec["seed"] != seed
        or meta["settings"]["seed"] != seed
    ):
        raise ValueError("incompatible study checkpoint")
    dtype = getattr(torch, run.plan["training"]["precision"])
    model = run.adapter.build(run.plan, name).to(dtype=dtype)
    model.load_state_dict(state["model"])
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != meta[
        "parameters"
    ] or any(not p.isfinite().all() for p in model.parameters()):
        raise ValueError("incorrect or nonfinite weights")
    return model.eval(), log


def inspect(task: Adapter, supplied=None):
    """Independently rebuild the initial state, exposure and every saved weight digest."""
    path = task.path
    initialize(task.cfg)
    task.factory()
    if supplied is not None:
        for label, data in supplied["checkpoints"].items():
            if file_sha(path / f"{label}.pt") != data["file_sha256"]:
                raise ValueError("checkpoint hash mismatch")
    restart = load(path / "last.pt")
    log = restart["log"]
    info = task.audit(log)
    info["rng_sha256"] = state_digest(restart["rng"])
    info["optimizer_sha256"] = state_digest([restart["optimizer"], restart["scheduler"]])
    if (
        restart["scheduler"]["last_epoch"] != task.cfg.steps
        or not restart["optimizer"]["state"]
        or any(int(v["step"]) != task.cfg.steps for v in restart["optimizer"]["state"].values())
    ):
        raise ValueError("incomplete optimizer state")
    info["checkpoints"] = {}
    steps = checkpoint_steps(task.work.milestones, log["best_step"])
    for label, step in steps.items():
        file = path / f"{label}.pt"
        checksum = file_sha(file)
        model, saved = restore(task.run, file, checksum, info["name"], info["seed"])
        if saved["step"] != step or saved["meta"] != log["meta"]:
            raise ValueError("incorrect snapshot metadata")
        if label == "last":
            with torch.no_grad():
                if task.validate(model) != log["history"][-1]["validation"]:
                    raise ValueError("nonrepeatable restored validation")
        info["checkpoints"][label] = {
            "file_sha256": checksum,
            "weights_sha256": digest_weights(model),
            "step": step,
        }
    if supplied is not None and info != {k: supplied[k] for k in info}:
        raise ValueError("published training record changed")
    return info


def cell(run, root, name, seed, *, resume=False, stop_at=None):
    task = run.task(root, name, seed)
    if stop_at is not None and not 0 < stop_at < task.cfg.steps:
        raise ValueError("invalid interruption point")
    restart = preemption(task.path, resume)
    log = fit(task.factory, task, task.cfg, task.path, resume=restart, stop_at=stop_at)
    if log["step"] != task.cfg.steps:
        return log
    info = inspect(task)
    info.update(peak_bytes=memory_check(), resumed=resume)
    publish(task.path / "fit.json", info)
    return info


def sweep(run, root: Path, *, resume=False, interrupt=False):
    """Run in one process. On resume skip only hash-checked completed fits."""
    start = time.perf_counter()
    record = {"schedule": run.schedule, "exercise_restart": interrupt}
    if resume:
        if (root / "complete.json").exists() or read(root / "plan.json") != record:
            raise ValueError("already complete or incompatible resumption")
    else:
        root.mkdir(parents=True, exist_ok=False)
        publish(root / "plan.json", record)
    files = {}
    for i, (name, seed) in enumerate(run.cells):
        folder = root / f"{name}-{seed}"
        path = folder / "fit.json"
        if resume and path.exists():
            inspect(run.task(root, name, seed), read(path))
        else:
            if interrupt and seed == run.cells[0][1] and not folder.exists():
                k = run.task(root, name, seed).cfg.steps
                cell(run, root, name, seed, stop_at=max(1, k * 57 // 100))
            info = cell(run, root, name, seed, resume=folder.exists())
            print(i + 1, "/", len(run.cells), name, seed, info["snapshot_cpu_s"], flush=True)
        files[folder.name] = file_sha(path)
    publish(
        root / "complete.json",
        {
            "fits": files,
            "run_sha256": run.digest,
            "last_invocation_s": time.perf_counter() - start,
            "resumed": resume,
        },
    )


def seal(run, root, output):
    """Bind a stage to its complete set of fitted weights, controls, histories and RNG."""
    finish = read(root / "complete.json")
    if finish["run_sha256"] != run.digest or len(finish["fits"]) != len(run.cells):
        raise ValueError("different study or incomplete training")
    records = []
    for name, seed in run.cells:
        task = run.task(root, name, seed)
        path = task.path / "fit.json"
        if file_sha(path) != finish["fits"][task.path.name]:
            raise ValueError("changed completed fit")
        fit_record = read(path)
        inspect(task, fit_record)
        records.append(fit_record)
    run.adapter.audit(run.stage, records, run.plan)
    controls = run.adapter.fixed(run.development)
    output.mkdir(exist_ok=False, parents=True)
    publish(output / "training.json.gz", records)
    publish(output / "controls.json", controls)
    if run.stage == "pilot" and hasattr(run.adapter, "budget"):
        publish(output / "budget.json", run.adapter.budget(run.plan, records))
    lock = {
        "run_sha256": run.digest,
        "training_sha256": sha(records),
        "controls_sha256": sha(controls),
        "stage": run.stage,
        "fits": len(records),
        "checkpoints": sum(len(r["checkpoints"]) for r in records),
        "updates": sum(r["settings"]["steps"] for r in records),
        "update_cpu_s": sum(r["snapshot_cpu_s"]["last"] for r in records),
        "fit_elapsed_s": sum(r["fit_elapsed_s"] for r in records),
        "peak_training_bytes": max(r["peak_bytes"] for r in records),
        "audit_peak_bytes": memory_check(),
        "completion": {k: v for k, v in finish.items() if k != "fits"},
        "runtime": {
            k: load(root / f"{run.cells[0][0]}-{run.cells[0][1]}" / "last.pt")["log"]["meta"][k]
            for k in ("device", "threads", "torch", "python")
        },
    }
    publish(output / "lock.json", lock)
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exercise-restart", action="store_true")
    parser.add_argument(
        "--seal", type=Path, help="check completed training and write lock only"
    )
    args = parser.parse_args()
    run = Run(Study(args.study), args.stage)
    if args.seal:
        if args.resume or args.exercise_restart:
            parser.error("seal is read-only on the training directory")
        print(seal(run, args.directory, args.seal))
    else:
        sweep(run, args.directory, resume=args.resume, interrupt=args.exercise_restart)


if __name__ == "__main__":
    main()
