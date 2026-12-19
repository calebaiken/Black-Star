"""Validate budgets, weights and histories before any external holdout access."""

import argparse
import math
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import torch

from ...generalization.manifest import file_sha
from ...generalization.partition import sha, write
from ..components import primitives
from ..config import RECORDS, read
from ..data import development
from ..lock import checked_checkpoint, verify_fit
from ..problems import FAMILIES
from ..report import compress, unpack
from . import VERSION
from .design import ROOT, banks, create, decoders, grid, rates, settings
from .train import make_task, restore, specification


def linear_control(cfg):
    """Float64 least squares on primitive training rows only, using all four features."""
    data = primitives(cfg["primitive_seed"], "decrement")
    x, y = (torch.tensor(v, dtype=torch.float64) for v in zip(*data))
    rank = int(torch.linalg.matrix_rank(x))
    if rank != x.shape[1]:
        raise ValueError("unidentified linear operator")
    w = torch.linalg.lstsq(x, y, driver="gels").solution
    residual = (x @ w - y).abs().max().item()
    if not math.isfinite(residual) or residual > 1e-10:
        raise ValueError("training residual exceeds tolerance")
    return {
        "data_sha256": sha(data),
        "rank": rank,
        "rows": len(x),
        "weights": w.tolist(),
        "max_train_residual": residual,
    }


def rate_audit(actual, budget, plan=None, families=None):
    """Check actual logged rates including the first and last update."""
    expected = rates(budget.steps, asdict(budget))
    if len(actual) != len(expected) or any(
        not math.isclose(a, b, rel_tol=1e-12) for a, b in zip(actual, expected)
    ):
        raise ValueError("learning rate history differs")
    if budget.schedule == "constant" and set(actual) != {budget.lr}:
        raise ValueError("changed constant rate")
    result = {"sum": math.fsum(actual), "first": actual[0], "last": actual[-1]}
    if plan is not None:
        groups = defaultdict(list)
        for row_ids, size in zip(plan, actual, strict=True):
            names = {families[i] for i in row_ids}
            if len(names) != 1:
                raise ValueError("mixed-family batch")
            groups[names.pop()].append(size)
        if set(groups) != set(FAMILIES) or any(
            len(v) != budget.steps // 3 for v in groups.values()
        ):
            raise ValueError("unmatched family counts")
        result["family"] = {k: math.fsum(v) for k, v in groups.items()}
    return result


def check_fit(directory, name, seed, cfg, families):
    task, budget = make_task(cfg, name, seed)
    entry = verify_fit(directory, task, budget, cfg, restore)
    log = read(directory / "history.json")
    if entry["history_sha256"] != sha(log["history"]) or entry["meta"] != log["meta"]:
        raise ValueError("separate training log changed")
    actual = [v["lr"] for v in log["history"]]
    plan = task.plan if name in decoders(cfg) else None
    entry["rate"] = rate_audit(actual, budget, plan, families)
    return entry


def compare_legacy(fits, cfg):
    """Compare model tensors and numerical traces. Metadata and serialized bytes differ."""
    old = read(RECORDS / "training.json")["fits"]
    aliases = {
        "reader_canonical": "reader",
        "reader_varied": "reader_varied",
        "units_original": "units",
    }
    changes = defaultdict(list)
    n = 0
    for name, seed in grid(cfg):
        if seed not in cfg["seeds"] or not (name.endswith("_cosine") or name in aliases):
            continue
        n += 1
        key = f"{name}-{seed}"
        prior = old[f"{aliases.get(name, name.removesuffix('_cosine'))}-{seed}"]
        item = fits[key]
        for label in ("best", "last"):
            if (
                item["checkpoints"][label]["weights_sha256"]
                != prior["checkpoints"][label]["weights_sha256"]
            ):
                changes[label].append(key)
        for k in ("history_sha256", "lr_sha256", "exposure_sha256", "supervised_tokens"):
            if item[k] != prior[k]:
                changes[k].append(key)
    return {"comparisons": n, "mismatches": dict(changes)}


def check_pairs(fits, cfg):
    if set(fits) != {f"{m}-{s}" for m, s in grid(cfg)}:
        raise ValueError("incomplete training grid")
    for name, seed in grid(cfg):
        item = fits[f"{name}-{seed}"]
        meta = item["meta"]["task"]
        method, budget = specification(cfg, name, seed, False)
        if (
            meta["name"] != name
            or meta["method"] != method
            or meta["seed"] != seed
            or meta["version"] != VERSION
            or meta["smoke"]
            or meta["config_sha256"] != sha(cfg)
            or item["meta"]["settings"] != asdict(budget)
            or item["step"] != budget.steps
        ):
            raise ValueError("cell identity changed")
        if name in decoders(cfg):
            arch, order, profile = name.split("_")
            ref = fits[f"{arch}_shuffle_{profile}-{seed}"]
            seq = fits[f"small_{order}_flat-{seed}"]
            same = ("initial_sha256", "multiset_sha256")
            if (
                meta["ordered_sha256"] != seq["meta"]["task"]["ordered_sha256"]
                or item["supervised_tokens"] != 22400
                or item["answer_tokens"] != 22400
                or item["presentations"] != 4800
                or meta["initial_sha256"]
                != fits[f"{arch}_shuffle_flat-{seed}"]["meta"]["task"]["initial_sha256"]
                or item["rate"] != fits[f"small_{order}_{profile}-{seed}"]["rate"]
                or (profile != "cosine" and len(set(item["rate"]["family"].values())) != 1)
            ):
                raise ValueError("decoder budget, rate assignment or pairing changed")
        elif name.startswith("reader_"):
            ref = fits[f"reader_varied-{seed}"]
            same = ("initial_sha256", "ordered_sha256")
            if name != "reader_canonical":
                same += ("views_sha256",)
        else:
            ref = fits[f"units_original-{seed}"]
            same = ("initial_sha256", "ordered_sha256", "primitive_sha256")
        if any(meta[k] != ref["meta"]["task"][k] for k in same) or any(
            item[k] != ref[k]
            for k in ("lr_sha256", "exposure_sha256", "supervised_tokens", "presentations")
        ):
            raise ValueError("unpaired inputs, rates or supervision")


def freeze(directory, output):
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    directory, output = Path(directory), Path(output)
    if output.exists():
        raise FileExistsError(output)
    finished = read(directory / "finished.json")
    if read(directory / "plan.json") != cfg or finished["fits"] != len(grid(cfg)):
        raise ValueError("unregistered or incomplete study")
    design, payload = create()
    if design != read(ROOT / "design.json") or sha(payload) != sha(banks()):
        raise ValueError("development or exposure changed")
    families = [r.family for r in development(cfg["development_seed"]) if r.split == "train"]
    fits = {}
    for method, seed in grid(cfg):
        name = f"{method}-{seed}"
        fits[name] = check_fit(directory / name, method, seed, cfg, families)
    check_pairs(fits, cfg)
    summary = {
        "version": VERSION,
        "checkpoint": "last",
        "config_sha256": sha(cfg),
        "design_sha256": sha(design),
        "sweep": finished,
        "legacy": compare_legacy(fits, cfg),
        "linear_control": linear_control(cfg),
        "training_seconds": math.fsum(r["training_seconds"] for r in fits.values()),
        "peak_process_bytes": max(r["peak_process_bytes"] for r in fits.values()),
        "actual_updates": sum(r["step"] for r in fits.values()),
        "fits_sha256": sha(fits),
    }
    output.mkdir(parents=True, exist_ok=False)
    compress(output / "training.json.gz", fits)
    write(output / "training_audit.json", summary)
    return summary


def load_lock(directory):
    summary = read(directory / "training_audit.json")
    fits = unpack(directory / "training.json.gz")
    cfg = settings()
    actual = summary["linear_control"]
    expected = linear_control(cfg)
    if (
        summary["version"] != VERSION
        or summary["checkpoint"] != "last"
        or summary["config_sha256"] != sha(cfg)
        or summary["design_sha256"] != sha(read(ROOT / "design.json"))
        or summary["fits_sha256"] != sha(fits)
        or any(actual[k] != expected[k] for k in ("data_sha256", "rank", "rows"))
        or not (0 <= actual["max_train_residual"] <= 1e-10)
        or len(actual["weights"]) != 4
        or any(
            not math.isclose(a, b, abs_tol=1e-12, rel_tol=0)
            for a, b in zip(actual["weights"], expected["weights"])
        )
    ):
        raise ValueError("invalid training lock")
    check_pairs(fits, cfg)
    return summary, fits


def preflight(study, fits):
    for name, item in fits.items():
        if file_sha(study / name / "last.pt") != item["checkpoints"]["last"]["file_sha256"]:
            raise ValueError(f"changed checkpoint for {name}")


def locked_model(study, fits, method, seed):
    name = f"{method}-{seed}"
    entry = fits[name]
    model, log = checked_checkpoint(study / name, "last", entry, restore)
    if sha(log["history"]) != entry["history_sha256"]:
        raise ValueError("history changed")
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    print(freeze(args.study, args.output))
