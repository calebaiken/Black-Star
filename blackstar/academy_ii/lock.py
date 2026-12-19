"""Validate the whole training grid and freeze last checkpoints before any holdout access."""

import argparse
from dataclasses import asdict
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from ..generalization.train import digest_weights
from . import VERSION
from .components import OPERATIONS, READERS
from .config import RECORDS, grid, read, settings
from .data import development
from .predictions import fit_controls
from .problems import FAMILIES
from .train import build, check_exposure, make_task, restore


def forgetting(curve):
    """Validation only. Record the peak to make zero-floor cases explicit."""
    result = {}
    for family in FAMILIES:
        acc = [v[family + "_exact"] for v in curve]
        loss = [v[family + "_loss"] for v in curve]
        result[family] = {
            "peak": max(acc),
            "peak_step": curve[acc.index(max(acc))]["step"],
            "final": acc[-1],
            "accuracy_drop": max(acc) - acc[-1],
            "loss_increase": loss[-1] - min(loss),
        }
    return result


def checked_checkpoint(directory, label, entry, reopen=restore):
    path = directory / f"{label}.pt"
    signature = entry["checkpoints"][label]
    if file_sha(path) != signature["file_sha256"]:
        raise ValueError(f"checkpoint bytes changed in {directory.name}")
    model, log = reopen(path)
    expected = entry["step" if label == "last" else "best_step"]
    if (
        log["step"] != expected
        or log["meta"] != entry["meta"]
        or digest_weights(model) != signature["weights_sha256"]
    ):
        raise ValueError(f"checkpoint contents changed in {directory.name}")
    return model, log


def check_fit(directory, method, seed, cfg):
    """Check both saved models, the exact supervision plan and all logged validations."""
    task, budget = make_task(cfg, method, seed)
    return verify_fit(directory, task, budget, cfg, restore)


def verify_fit(directory, task, budget, cfg, reopen):
    """Compare a complete training record with its independently rebuilt task."""
    entry = read(directory / "fit.json")
    method, seed = task.metadata["method"], budget.seed
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        task.metadata["initial_sha256"] = digest_weights(build(method, cfg))
    if (
        entry["step"] != budget.steps
        or entry["meta"]["task"] != task.metadata
        or entry["meta"]["settings"] != asdict(budget)
        or entry["meta"]["threads"] != cfg["threads"]
        or entry["meta"]["device"] != "cpu"
    ):
        raise ValueError(f"wrong training settings for {directory.name}")
    checked_checkpoint(directory, "best", entry, reopen)
    model, log = checked_checkpoint(directory, "last", entry, reopen)
    curve = [
        {"step": v["step"], **v["validation"]} for v in log["history"] if "validation" in v
    ]
    if (
        [v["step"] for v in log["history"]] != list(range(1, budget.steps + 1))
        or [v["step"] for v in curve]
        != list(range(budget.validate_every, budget.steps + 1, budget.validate_every))
        or entry["curve"] != curve
        or entry["best_step"] != min(curve, key=lambda v: v["loss"])["step"]
        or entry["lr_sha256"] != sha([v["lr"] for v in log["history"]])
        or entry["exposure_sha256"] != check_exposure(log, task, method)
        or entry["presentations"] != sum(log["exposure"].values())
        or entry["supervised_tokens"] != log["tokens"]
        or entry["answer_tokens"] != log.get("answer_tokens", 0)
        or entry["training_seconds"] != log["seconds"]
        or entry["tokens_per_second"] != log["tokens_per_second"]
        or entry["presentations_per_second"] != entry["presentations"] / log["seconds"]
    ):
        raise ValueError(f"inconsistent logged measurements for {directory.name}")
    if method == "units" and entry["weights"] != {
        k: v.tolist() for k, v in model.state_dict().items()
    }:
        raise ValueError("operator parameter mismatch")
    if method not in READERS + OPERATIONS:
        entry["forgetting"] = forgetting(curve)
    entry["history_sha256"] = sha(log["history"])
    return entry


def check_grid(entries, cfg):
    if set(entries) != {f"{m}-{s}" for m, s in grid(cfg)}:
        raise ValueError("incomplete training grid")
    for method, seed in grid(cfg):
        item = entries[f"{method}-{seed}"]
        spec = item["meta"]["task"]
        if (
            spec["method"] != method
            or spec["seed"] != seed
            or spec["smoke"]
            or spec["config_sha256"] != sha(cfg)
            or item["step"] != cfg["decoder"]["steps"]
        ):
            raise ValueError("wrong fit identity or budget")
        if method in OPERATIONS:
            other = entries[f"units-{seed}"]["meta"]["task"]
            if any(spec[k] != other[k] for k in ("ordered_sha256", "primitive_sha256")):
                raise ValueError("primitive orders or labels differ")
            continue
        if method in READERS:
            ref = entries[f"reader-{seed}"]
        else:
            ref = entries[f"{method.split('_')[0]}_shuffle-{seed}"]
            if (
                method != "small_heterogeneous"
                and spec["multiset_sha256"] != ref["meta"]["task"]["multiset_sha256"]
            ):
                raise ValueError("different minibatch multisets")
            if (
                method not in ("small_trace_updates", "small_answer_mask")
                and item["supervised_tokens"] != ref["supervised_tokens"]
            ):
                raise ValueError("unmatched supervised tokens")
            if (
                method == "small_trace_tokens"
                and item["answer_tokens"]
                != entries[f"small_answer_mask-{seed}"]["answer_tokens"]
            ):
                raise ValueError("different primary answer budgets")
        if spec["initial_sha256"] != ref["meta"]["task"]["initial_sha256"] or any(
            item[k] != ref[k] for k in ("lr_sha256", "exposure_sha256", "presentations")
        ):
            raise ValueError("unmatched paired initialization, rates or exposure")


def freeze(directory, path):
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    directory, path = Path(directory), Path(path)
    if path.exists():
        raise FileExistsError(path)
    finished = read(directory / "finished.json")
    if read(directory / "plan.json") != cfg or finished["fits"] != len(grid(cfg)):
        raise ValueError("unregistered or incomplete study")
    entries = {}
    for method, seed in grid(cfg):
        name = f"{method}-{seed}"
        entries[name] = check_fit(directory / name, method, seed, cfg)
    check_grid(entries, cfg)
    result = {
        "version": VERSION,
        "budget_sha256": sha(read(RECORDS / "budget.json")),
        "config_sha256": sha(cfg),
        "checkpoint": "last",
        "sweep": finished,
        "training_seconds": sum(e["training_seconds"] for e in entries.values()),
        "max_peak_process_bytes": max(e["peak_process_bytes"] for e in entries.values()),
        "control_weights": fit_controls([r for r in development() if r.split == "train"]),
        "fits": entries,
    }
    write(path, result)
    return result


def load_lock(path):
    locked = read(path)
    cfg = settings()
    if (
        locked["version"] != VERSION
        or locked["budget_sha256"] != sha(read(RECORDS / "budget.json"))
        or locked["config_sha256"] != sha(cfg)
        or locked["checkpoint"] != "last"
        or set(locked["control_weights"]) != {"affine", "product"}
    ):
        raise ValueError("mismatched training lock")
    check_grid(locked["fits"], cfg)
    return locked


def locked_model(directory, method, seed, locked):
    name = f"{method}-{seed}"
    entry = locked["fits"][name]
    model, log = checked_checkpoint(Path(directory) / name, "last", entry)
    if sha(log["history"]) != entry["history_sha256"]:
        raise ValueError("history changed")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print("Training lock", sha(freeze(args.study, args.output)))
