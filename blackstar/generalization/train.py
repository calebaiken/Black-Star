"""Train one preregistered group or seed at a time on CPU. No final-key access."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from ..nano import T
from ..training import Settings, fingerprint, fit, load
from .arithmetic import METHODS, NumericStudy, arithmetic
from .dataset import VERSION, development
from .decoder import DecoderStudy, decoder
from .partition import public_rows, sha
from .schedule import NANO, SMALL

CONFIG = Path("configs/generalization.json")
GROUPS = {"small": SMALL, "nano": NANO, "arithmetic": METHODS}


def configuration():
    plan = json.loads(CONFIG.read_text())
    if plan["dataset"] != VERSION or any(tuple(plan[k]) != v for k, v in GROUPS.items()):
        raise ValueError("training plan mismatch")
    return plan


def build(meta):
    method = meta["method"]
    if method in METHODS:
        return arithmetic(method)
    return decoder(method, meta["shape"])


def digest_weights(model, trunk=False):
    digest = hashlib.sha256()
    for name, t in model.state_dict().items():
        if trunk and name.startswith("tagger."):
            continue
        digest.update(name.encode())
        digest.update(str((tuple(t.shape), t.dtype)).encode())
        digest.update(t.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def restore(path):
    state = load(Path(path))
    record = state.get("log", state)
    meta = record["meta"]
    task = meta["task"]
    if (
        task["version"] != VERSION
        or task["tokenizer"] != T.VERSION
        or task["seed"] != meta["settings"]["seed"]
        or task["sha256"] != fingerprint(development())
    ):
        raise ValueError("incompatible partition, schema or tokenizer")
    model = build(task).to(dtype=getattr(torch, meta["settings"]["precision"]))
    model.load_state_dict(state["model"])
    if sum(p.numel() for p in model.parameters()) != meta["parameters"]:
        raise ValueError("parameter count mismatch")
    return model.eval(), record


def train_one(method, seed, directory, *, resume=False, stop_at=None):
    plan = configuration()
    if method not in (*SMALL, *NANO, *METHODS) or seed not in plan["seeds"]:
        raise ValueError("not a registered training condition")
    rows = public_rows()
    spec = {
        "method": method,
        "seed": seed,
        "version": VERSION,
        "tokenizer": T.VERSION,
        "sha256": fingerprint(rows),
        "config_sha256": sha(plan),
        "shape": plan["small_shape"] if method in SMALL else {},
    }
    budget = plan["numeric" if method in METHODS else "decoder"].copy()
    if method in SMALL:
        budget["lr"] = plan["small_lr"]
    cfg = Settings(seed=seed, **budget)
    task = (NumericStudy if method in METHODS else DecoderStudy)(rows, spec)

    def factory():
        model = build(spec).to(dtype=getattr(torch, cfg.precision))
        spec["initial_trunk_sha256"] = digest_weights(model, True)
        return model

    path = Path(directory) / f"{method}-{seed}"
    log = fit(
        factory,
        task,
        cfg,
        path,
        resume=resume and (path / "last.pt").is_file(),
        stop_at=stop_at,
    )
    if log["step"] == cfg.steps:
        counts = log["exposure"]
        if len(counts) != 324 or set(counts.values()) != {cfg.batch * cfg.steps // 324}:
            raise ValueError("unmatched training examples")
        for name, target in (("last", cfg.steps), ("best", log["best_step"])):
            model, record = restore(path / f"{name}.pt")
            if record["step"] != target or record["meta"] != log["meta"]:
                raise ValueError("reloaded checkpoint mismatch")
            with torch.no_grad():
                validation = task.validate(model)
            if validation != log["history"][target - 1]["validation"]:
                raise ValueError("restored validation metrics changed")
    return log


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    choose = p.add_mutually_exclusive_group()
    choose.add_argument("--group", choices=list(GROUPS))
    choose.add_argument("--methods", nargs="+", choices=(*NANO, *SMALL, *METHODS))
    p.add_argument("--seeds", nargs="+", type=int)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--stop-at", type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    methods = args.methods or (GROUPS[args.group] if args.group else NANO + SMALL + METHODS)
    for seed in args.seeds or configuration()["seeds"]:
        for method in methods:
            start = time.perf_counter()
            log = train_one(
                method, seed, args.directory, resume=args.resume, stop_at=args.stop_at
            )
            print(
                method,
                seed,
                log["step"],
                log["tokens"],
                round(time.perf_counter() - start, 3),
                flush=True,
            )


if __name__ == "__main__":
    main()
