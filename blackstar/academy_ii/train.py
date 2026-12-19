"""Run one fixed Academy II fit. Input access is limited to the development catalogue."""

import argparse
import gzip
import json
import sys
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from ..generalization.train import digest_weights
from ..nano import T
from ..training import Settings, fingerprint, fit, load
from . import VERSION
from .components import OPERATIONS, READERS, ArithmeticTask, TagTask, component
from .config import RECORDS, methods, read, settings
from .data import development
from .decoders import DecoderTask, decoder


def peak_bytes():
    """Peak working set on Windows, maximum process RSS on Linux and macOS."""
    if sys.platform == "win32":
        import ctypes as c
        from ctypes import wintypes as w

        class Counters(c.Structure):
            _fields_ = [
                ("size", w.DWORD),
                ("faults", w.DWORD),
                ("peak", c.c_size_t),
                ("other", c.c_size_t * 7),
            ]

        v = Counters()
        v.size = c.sizeof(v)
        current = c.windll.kernel32.GetCurrentProcess
        current.restype = w.HANDLE
        info = c.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [w.HANDLE, c.POINTER(Counters), w.DWORD]
        if not info(current(), c.byref(v), v.size):
            raise OSError("process memory query failed")
        return v.peak
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )


def build(method, config):
    if method in READERS + OPERATIONS:
        return component(method, config)
    return decoder(method, config)


def budget(config, method, seed, smoke):
    if method not in methods(config) or seed not in config["seeds"]:
        raise ValueError("unregistered method or seed")
    options = config["decoder"].copy()
    if smoke:
        options.update(steps=3, validate_every=3)
    if method in config["component_lr"]:
        options["lr"] = config["component_lr"][method]
    return Settings(seed=seed, **options)


def make_task(config, method, seed, smoke=False):
    cfg = budget(config, method, seed, smoke)
    meta = {
        "version": VERSION,
        "method": method,
        "seed": seed,
        "tokenizer": T.VERSION,
        "config_sha256": sha(config),
        "smoke": smoke,
    }
    if method in OPERATIONS:
        return ArithmeticTask(meta, cfg, config["primitive_seed"]), cfg
    rows = development(config["development_seed"])
    meta["development_sha256"] = fingerprint(rows)
    if meta["development_sha256"] != read(RECORDS / "dataset.json")["development_sha256"]:
        raise ValueError("development rows changed")
    if method in READERS:
        return TagTask(rows, meta, cfg), cfg
    frozen = None
    if not smoke:
        bank = json.loads(gzip.decompress((RECORDS / "batches.json.gz").read_bytes()))
        lock = read(RECORDS / "budget.json")
        if (
            sha(bank) != lock["banks_sha256"]
            or sha([r.id for r in rows if r.split == "train"]) != lock["ordered_row_ids_sha256"]
        ):
            raise ValueError("invalid bank commitment")
        frozen = bank[str(seed)]
    task = DecoderTask(rows, meta, cfg, frozen=frozen)
    if not smoke:
        exp = next(r for r in read(RECORDS / "exposure.json") if r["seed"] == seed)
        commitment = exp["plans"][meta["order"]]
        if any(meta[k] != commitment[k] for k in ("ordered_sha256", "multiset_sha256")):
            raise ValueError("unmatched schedule")
    return task, cfg


def restore(path):
    """Restore only a trusted local file. The evaluator also checks the locked file hash."""
    state = load(path)
    log = state.get("log", state)
    meta = log["meta"]
    spec = meta["task"]
    config = settings()
    method = spec["method"]
    cfg = budget(config, method, spec["seed"], spec["smoke"])
    if (
        spec["version"] != VERSION
        or spec["tokenizer"] != T.VERSION
        or spec["config_sha256"] != sha(config)
        or meta["settings"] != asdict(cfg)
        or (
            method not in OPERATIONS
            and spec["development_sha256"]
            != read(RECORDS / "dataset.json")["development_sha256"]
        )
    ):
        raise ValueError("incompatible checkpoint")
    model = build(method, config)
    if sum(p.numel() for p in model.parameters()) != meta["parameters"]:
        raise ValueError("parameter mismatch")
    model.load_state_dict(state["model"])
    return model.eval(), log


def check_exposure(log, task, method):
    count = Counter()
    for ids in task.plan:
        if method in OPERATIONS:
            for j, sub in enumerate(ids):
                count.update(str(j * 320 + i) for i in sub)
        else:
            count.update(map(str, ids))
    if log["exposure"] != count:
        raise ValueError("actual exposure differs from plan")
    if method not in READERS + OPERATIONS and (
        log["tokens"] != task.metadata["planned_tokens"]
        or log["answer_tokens"] != task.metadata["planned_answer_tokens"]
    ):
        raise ValueError("supervised-token discrepancy")
    return sha(count)


def run(directory, method, seed, *, smoke=False, resume=False, stop_at=None):
    return run_fit(
        directory,
        method,
        seed,
        settings(),
        make_task,
        restore,
        smoke=smoke,
        resume=resume,
        stop_at=stop_at,
    )


def run_fit(directory, name, seed, config, prepare, reopen, *, smoke, resume, stop_at):
    """Shared single-fit lifecycle for registered Academy protocols."""
    start = time.perf_counter()
    torch.set_num_threads(config["threads"])
    directory = Path(directory)
    if directory.exists() and (not resume or (directory / "fit.json").exists()):
        raise FileExistsError(directory)
    if resume and not (directory / "last.pt").is_file():
        raise FileNotFoundError("resume requires a last checkpoint")
    task, cfg = prepare(config, name, seed, smoke)
    method = task.metadata["method"]

    def factory():
        model = build(method, config)
        task.metadata["initial_sha256"] = digest_weights(model)
        return model

    log = fit(factory, task, cfg, directory, resume=resume, stop_at=stop_at)
    if log["step"] != cfg.steps:
        return log
    exposure_sha = check_exposure(log, task, method)
    files = {}
    for label, step in [("best", log["best_step"]), ("last", cfg.steps)]:
        source = directory / f"{label}.pt"
        model, state = reopen(source)
        with torch.no_grad():
            current = task.validate(model)
        if (
            state["step"] != step
            or state["meta"] != log["meta"]
            or current != log["history"][step - 1]["validation"]
        ):
            raise ValueError("checkpoint restoration failed")
        files[label] = {
            "file_sha256": file_sha(source),
            "weights_sha256": digest_weights(model),
        }
    entry = {
        "step": log["step"],
        "best_step": log["best_step"],
        "meta": log["meta"],
        "checkpoints": files,
        "curve": [
            {"step": v["step"], **v["validation"]} for v in log["history"] if "validation" in v
        ],
        "lr_sha256": sha([v["lr"] for v in log["history"]]),
        "exposure_sha256": exposure_sha,
        "presentations": sum(log["exposure"].values()),
        "supervised_tokens": log["tokens"],
        "answer_tokens": log.get("answer_tokens", 0),
        "training_seconds": log["seconds"],
        "tokens_per_second": log["tokens_per_second"],
        "presentations_per_second": sum(log["exposure"].values()) / log["seconds"],
        "peak_process_bytes": peak_bytes(),
        "elapsed_with_reload": time.perf_counter() - start,
    }
    if method == "units":
        entry["weights"] = {k: v.tolist() for k, v in model.state_dict().items()}
    write(directory / "fit.json", entry)
    return entry


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--method", default="small_shuffle")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    entry = run(args.directory, args.method, args.seed, smoke=args.smoke, resume=args.resume)
    print(
        args.method,
        args.seed,
        entry["step"],
        entry["supervised_tokens"],
        round(entry["training_seconds"], 3),
        entry["peak_process_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
