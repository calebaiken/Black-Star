"""Lock final weights and per-run learning curves before unblinding."""

import argparse
import hashlib
import json
from pathlib import Path

import torch

from .partition import sha
from .train import GROUPS, configuration, digest_weights, restore


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def entry(folder, method, seed, plan):
    directory = Path(folder) / f"{method}-{seed}"
    model, log = restore(directory / "last.pt")
    meta = log["meta"]
    task = meta["task"]
    if (
        task["method"] != method
        or task["seed"] != seed
        or task["config_sha256"] != sha(plan)
        or log["step"] != meta["settings"]["steps"]
    ):
        raise ValueError(f"incomplete or mismatched run {directory}")
    n = meta["settings"]["steps"] * meta["settings"]["batch"]
    if len(log["exposure"]) != 324 or set(log["exposure"].values()) != {n // 324}:
        raise ValueError("unequal exposure")
    item = {
        "method": method,
        "seed": seed,
        "parameters": meta["parameters"],
        "initial_sha256": task["initial_trunk_sha256"],
        "path": directory.name,
        "draws": n,
        "exposure_per_row": n // 324,
        "steps": log["step"],
        "tokens": log["tokens"],
        "answer_tokens": log.get("answer_tokens", 0),
        "best_step": log["best_step"],
        "seconds": log["seconds"],
        "estimated_parameter_grad_adam_bytes": meta["estimated_parameter_grad_adam_bytes"],
        "curve": [
            {"step": row["step"], **row["validation"]}
            for row in log["history"]
            if "validation" in row
        ],
        "checkpoints": {},
    }
    if "filter" in task:
        item["filter"] = task["filter"]
    if method == "nmu":
        item["multiplicative_weights"] = model.multiply.tolist()
        item["additive_weights"] = model.add.flatten().tolist()
    if "passes" in log:
        curve = item["curve"]
        item["easy_forgetting"] = (
            max(r["train_exact_1"] for r in curve) - curve[-1]["train_exact_1"]
        )
        item["first_90"] = next((r["step"] for r in curve if r["train_exact"] >= 0.9), None)
        item["bin_passes"] = [[block.count(i) for i in (1, 2, 3)] for block in log["passes"]]
    for name, step in (("last", log["step"]), ("best", log["best_step"])):
        path = directory / (name + ".pt")
        if name == "best":
            model, record = restore(path)
            if record["step"] != step or record["meta"] != meta:
                raise ValueError("incompatible best checkpoint")
        item["checkpoints"][name] = {
            "file_sha256": file_sha(path),
            "weights_sha256": digest_weights(model),
        }
    return item


def inventory(folder):
    plan = configuration()
    runs = {}
    for seed in plan["seeds"]:
        for group, methods in GROUPS.items():
            records = {method: entry(folder, method, seed, plan) for method in methods}
            if group == "small" or group == "nano":
                comparable = [r for k, r in records.items() if k != "A_baseline"]
                if len({r["initial_sha256"] for r in comparable}) != 1:
                    raise ValueError("paired models did not start from identical weights")
                budgets = {
                    r["tokens"]
                    for m, r in records.items()
                    if m not in ("derivation", "intermediate", "answer_mask")
                }
                if len(budgets) != 1:
                    raise ValueError("unmatched supervised-token budgets")
            for key, r in records.items():
                runs[f"{key}-{seed}"] = r
    return {"config": plan, "config_sha256": sha(plan), "runs": runs}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    manifest = inventory(args.directory)
    with args.output.open("x") as out:
        json.dump(manifest, out, allow_nan=False, sort_keys=True, separators=(",", ":"))
        out.write("\n")
    print("Weights locked", len(manifest["runs"]))
