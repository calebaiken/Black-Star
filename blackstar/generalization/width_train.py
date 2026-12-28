"""Paired width interventions. Training uses the public development data only."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import torch

from ..nano import T, prompt_ids
from ..training import Settings, fingerprint, load
from .followup import Reader, ReaderStudy, fit_and_reload, pad, tagged_operands
from .interfaces import role_targets
from .manifest import file_sha
from .partition import public_rows, sha, write
from .train import digest_weights
from .width_data import configuration

BASE = "fixed_digits"
ARCHIVED = "bidirectional_varied"


def methods(cfg):
    return [f"{d}_{e}" for d in cfg["exposures"] for e in cfg["encodings"]]


def encode(x, method):
    if method.endswith("_masked"):
        lo, hi = T.encode("09")
        return x.masked_fill((x >= lo) & (x <= hi), lo)
    return x


def variants(rows, exposure):
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        if row.split != "train":
            raise ValueError("only training examples allowed")
        groups[row.degree].append(i)
    adjacent = {a: b for v in groups.values() for a, b in zip(v, v[1:] + v[:1])}
    for i, row in enumerate(rows):
        other = rows[adjacent[i]]
        a, b = row.coefficient, row.offset
        pairs = {
            "fixed": [(a, b)],
            "exchange": [(a, b), (b, a)],
            "crossed": [(a, b), (b, a), (a, other.coefficient), (b, other.offset)],
        }[exposure]
        for phase in range(36):
            left, right = pairs[phase % len(pairs)]
            yield left, row.degree, right, phase % 9


class WidthStudy(ReaderStudy):
    def __init__(self, rows, metadata):
        self.metadata = metadata
        method = metadata["method"]
        train = [r for r in rows if r.split == "train"]
        valid = [r for r in rows if r.split == "validation"]
        self.count, self.variants = len(train), 36
        values = list(variants(train, method.split("_")[0]))
        metadata["variant_sha256"] = sha(values)
        x, y = zip(*(tagged_operands(*v) for v in values))
        self.x, self.y = encode(pad(x), method), pad(y, -100)
        self.vx = encode(pad([torch.tensor(prompt_ids(r.prompt)) for r in valid]), method)
        self.vy = pad([torch.tensor(role_targets(r)) for r in valid], -100)


def restore(path):
    state = load(path)
    log = state.get("log", state)
    cfg = configuration()
    spec = log["meta"]["task"]
    if (
        spec["config_sha256"] != sha(cfg)
        or spec["method"] not in methods(cfg)
        or spec["seed"] != log["meta"]["settings"]["seed"]
        or spec["tokenizer"] != T.VERSION
        or spec["sha256"] != fingerprint(public_rows())
    ):
        raise ValueError("incompatible width intervention")
    model = Reader(False, **cfg["reader"]["parser"])
    model.load_state_dict(state["model"])
    return model.eval(), log


def fit_one(root, cfg, rows, method, seed):
    spec = {
        "method": method,
        "seed": seed,
        "tokenizer": T.VERSION,
        "config_sha256": sha(cfg),
        "sha256": fingerprint(rows),
    }
    task = WidthStudy(rows, spec)

    def factory():
        model = Reader(False, **cfg["reader"]["parser"])
        spec["initial_sha256"] = digest_weights(model)
        return model

    budget = Settings(seed=seed, **cfg["reader"]["training"])
    return fit_and_reload(factory, task, budget, root / f"{method}-{seed}", restore)


def baseline():
    study = json.loads(Path("results/v05/followup.json").read_text())
    return {seed: runs[ARCHIVED] for seed, runs in study["training"].items()}


def paired_budget(record, original):
    if (
        record["meta"]["task"]["initial_sha256"] != original["meta"]["task"]["initial_sha256"]
        or record["tokens"] != original["tokens"]
        or record["meta"]["settings"] != original["meta"]["settings"]
        or record["meta"]["parameters"] != original["meta"]["parameters"]
    ):
        raise ValueError("unmatched budget or initialization")


def inventory(root, cfg):
    old = baseline()
    runs = {}
    for seed in cfg["seeds"]:
        group = {BASE: old[str(seed)]}
        for method in methods(cfg):
            if method == BASE:
                continue
            folder = root / f"{method}-{seed}"
            record = json.loads((folder / "fit.json").read_text())
            paired_budget(record, group[BASE])
            for part, hashes in record["checkpoints"].items():
                path = folder / (part + ".pt")
                model, log = restore(path)
                task = log["meta"]["task"]
                if (
                    task["method"] != method
                    or task["seed"] != seed
                    or log["meta"] != record["meta"]
                    or hashes["file_sha256"] != file_sha(path)
                    or hashes["weights_sha256"] != digest_weights(model)
                ):
                    raise ValueError("unmatched archive")
            group[method] = record
        runs[str(seed)] = group
    return {"config_sha256": sha(cfg), "training": runs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    choice = p.add_mutually_exclusive_group()
    choice.add_argument("--seeds", nargs="+", type=int)
    choice.add_argument("--lock", type=Path, help="record completed fits without training")
    args = p.parse_args()
    torch.set_num_threads(1)
    cfg = configuration()
    if args.lock:
        write(args.lock, inventory(args.root, cfg))
        return
    rows, old = public_rows(), baseline()
    for seed in args.seeds or cfg["seeds"]:
        if seed not in cfg["seeds"]:
            p.error("unregistered seed")
        for method in methods(cfg):
            if method != BASE:
                fit = fit_one(args.root, cfg, rows, method, seed)
                paired_budget(fit, old[str(seed)])
                print(seed, method, fit["tokens"], round(fit["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
