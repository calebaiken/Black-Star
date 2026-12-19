"""Train one Academy II follow-up cell or the preregistered sequential grid."""

import argparse
import random
from dataclasses import asdict
from pathlib import Path

import torch

from ...generalization.partition import sha
from ...nano import T
from ...training import Settings, fingerprint, load
from ..components import READERS, ArithmeticTask, TagTask
from ..config import read
from ..data import development
from ..decoders import DecoderTask
from ..schedule import occurrences
from ..sweep import run_grid
from ..train import build, run_fit
from . import VERSION
from .design import ROOT, banks, decoders, grid, settings


def specification(config, name, seed, smoke):
    if (name, seed) not in grid(config):
        raise ValueError("unregistered cell")
    options = config["decoder"].copy()
    if smoke:
        options.update(steps=3, validate_every=3)
    if name in decoders(config):
        method, profile = name.rsplit("_", 1)
        options.update(config["followup"]["profiles"][profile])
    else:
        if name.startswith("reader_"):
            method = "reader" if name == "reader_canonical" else "reader_varied"
        else:
            method = "units"
        options["lr"] = config["component_lr"][method]
    return method, Settings(seed=seed, **options)


def mask(tokens, name):
    """Hide identity from the tagger only. Span copying uses untouched source IDs."""
    if name in ("reader_canonical", "reader_varied"):
        return tokens
    if name not in ("reader_digits", "reader_classes"):
        raise ValueError("unknown input ablation")

    def collapse(x, low, high, substitute):
        a, b, v = (T.encode(letter)[0] for letter in (low, high, substitute))
        return torch.where((x >= a) & (x <= b), v, x)

    digits = collapse(tokens, "0", "9", "0")
    return collapse(digits, "a", "z", "x") if name == "reader_classes" else digits


class Crossed(ArithmeticTask):
    """Hold row IDs, labels, first two operands and the product stream fixed."""

    def __init__(self, metadata, cfg, seed, cycle):
        super().__init__(metadata, cfg, seed)
        x, y = self.data[1]
        n = len(x)
        if sorted(cycle) != [-3, 0, 3]:
            raise ValueError("wrong offset levels")
        rng = random.Random(f"phase/{cfg.seed}")
        phase = [rng.randrange(len(cycle)) for _ in range(n)]
        self.selection = [
            [i + n * ((phase[i] + visit) % len(cycle)) for i, visit in batch]
            for batch in occurrences(d for _, d in self.plan)
        ]
        expanded = x.repeat(len(cycle), 1)
        expanded[:, 2] = torch.tensor(cycle).repeat_interleave(n)
        self.data[1] = expanded, y.repeat(len(cycle))
        metadata["decrement_sha256"] = sha([cycle, self.selection])
        if not metadata["smoke"]:
            counts = torch.bincount(
                torch.tensor(self.selection).flatten(), minlength=len(expanded)
            )
            if not (counts == 5).all():
                raise ValueError("unbalanced counterfactual stream")

    def sample(self, step, cfg, log):
        original, _ = super().sample(step, cfg, log)
        return original, self.selection[step - 1]


def make_task(config, name, seed, smoke=False):
    method, budget = specification(config, name, seed, smoke)
    meta = {
        "version": VERSION,
        "name": name,
        "method": method,
        "seed": seed,
        "tokenizer": T.VERSION,
        "config_sha256": sha(config),
        "smoke": smoke,
    }
    if method == "units":
        args = meta, budget, config["primitive_seed"]
        if name == "units_crossed":
            return Crossed(*args, config["followup"]["offset_cycle"]), budget
        return ArithmeticTask(*args), budget

    rows = development(config["development_seed"])
    design = read(ROOT / "design.json")
    meta["development_sha256"] = fingerprint(rows)
    if (
        meta["development_sha256"] != design["development_sha256"]
        or sha([r.id for r in rows if r.split == "train"]) != design["training_ids_sha256"]
    ):
        raise ValueError("development rows changed")
    if method in READERS:
        task = TagTask(rows, meta, budget)
        task.x, task.vx = mask(task.x, name), mask(task.vx, name)
        meta["views_sha256"] = sha(task.selection)
        return task, budget

    if smoke:
        return DecoderTask(rows, meta, budget), budget
    fixed = banks()
    task = DecoderTask(rows, meta, budget, frozen=fixed["banks"][str(seed)])
    exposure = next(e for e in fixed["plans"] if e["seed"] == seed)
    prior = exposure["plans"][meta["order"]]
    if (
        any(meta[k] != prior[k] for k in ("ordered_sha256", "multiset_sha256"))
        or meta["planned_tokens"] != 22400
        or meta["planned_answer_tokens"] != 22400
    ):
        raise ValueError("unmatched minibatch plan or answer budget")
    return task, budget


def restore(path):
    """Load a trusted local fit, rejecting other studies and mismatched policies."""
    state = load(path)
    log = state.get("log", state)
    meta = log["meta"]
    spec = meta["task"]
    config = settings()
    if spec.get("version") != VERSION or spec.get("config_sha256") != sha(config):
        raise ValueError("incompatible follow-up checkpoint")
    method, budget = specification(config, spec["name"], spec["seed"], spec["smoke"])
    if (
        spec["method"] != method
        or spec["tokenizer"] != T.VERSION
        or meta["settings"] != asdict(budget)
        or (
            method != "units"
            and spec["development_sha256"] != read(ROOT / "design.json")["development_sha256"]
        )
    ):
        raise ValueError("incompatible follow-up checkpoint")
    model = build(method, config)
    if sum(p.numel() for p in model.parameters()) != meta["parameters"]:
        raise ValueError("parameter mismatch")
    model.load_state_dict(state["model"])
    return model.eval(), log


def run(directory, name, seed, *, smoke=False, resume=False, stop_at=None):
    return run_fit(
        directory,
        name,
        seed,
        settings(),
        make_task,
        restore,
        smoke=smoke,
        resume=resume,
        stop_at=stop_at,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method")
    mode.add_argument("--sweep", action="store_true")
    p.add_argument("--seed", type=int)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    if args.sweep:
        if args.seed is not None or args.smoke:
            p.error("the full sweep uses all registered cells")
        config = settings()
        run_grid(
            args.directory,
            args.resume,
            config,
            grid(config),
            "blackstar.academy_ii.followup.train",
        )
        return
    if args.seed is None:
        p.error("supply a registered --seed")
    result = run(args.directory, args.method, args.seed, smoke=args.smoke, resume=args.resume)
    print(
        args.method,
        args.seed,
        result["step"],
        result["supervised_tokens"],
        round(result["training_seconds"], 3),
        result["peak_process_bytes"],
        flush=True,
    )


if __name__ == "__main__":
    main()
