"""Score locked checkpoints without optimization. Development remains the default."""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..training import fingerprint
from .arithmetic import METHODS, ProductControl
from .dataset import paired_views
from .inference import decode, modular
from .interfaces import Query
from .metrics import summarize
from .partition import public_rows, release, sha, write
from .schedule import NANO, SMALL
from .train import configuration, digest_weights, restore


def locked_model(directory, method, seed, plan, lock):
    name = f"{method}-{seed}"
    model, log = restore(directory / name / "last.pt")
    task = log["meta"]["task"]
    if (
        task["config_sha256"] != sha(plan)
        or task["method"] != method
        or task["seed"] != seed
        or log["step"] != log["meta"]["settings"]["steps"]
    ):
        raise ValueError("model mismatch")
    if lock:
        target = lock["runs"][name]["checkpoints"]["last"]["weights_sha256"]
        if digest_weights(model) != target:
            raise ValueError("weights differ from locked training run")
    return model


def score(directory, output, rows, seed, plan, lock):
    output.mkdir(exist_ok=False, parents=True)
    queries = [Query(r.prompt, r.domain) for r in rows]
    results = {"seed": seed, "dataset_sha256": fingerprint(rows), "methods": {}}

    def save(name, predictions):
        start = time.perf_counter()
        record = summarize(rows, predictions)
        record["grading_seconds"] = time.perf_counter() - start
        # File hashes must not depend on the host's default text line endings.
        with (output / f"{name}.jsonl").open("x", encoding="utf-8", newline="\n") as f:
            for pred in predictions:
                f.write(json.dumps(asdict(pred), default=str, allow_nan=False) + "\n")
        from .manifest import file_sha

        record["prediction_sha256"] = file_sha(output / f"{name}.jsonl")
        results["methods"][name] = record

    extracted = None
    for name in NANO + SMALL:
        model = locked_model(directory, name, seed, plan, lock)
        start = time.perf_counter()
        pred = decode(model, name, queries)
        duration = time.perf_counter() - start
        if name == "D_extract":
            extracted = pred
        save(name, pred)
        results["methods"][name]["decoding_seconds"] = duration
        print(seed, name, "decoded", round(duration, 3), flush=True)
    models = {m: locked_model(directory, m, seed, plan, lock) for m in METHODS}
    control = ProductControl([r for r in public_rows() if r.split == "train"])
    start = time.perf_counter()
    outputs = modular(queries, extracted, models, control)
    results["modular_seconds"] = time.perf_counter() - start
    for name, pred in outputs.items():
        save(name, pred)
    write(output / "scores.json", results)
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed-file", type=Path)
    p.add_argument("--lock", type=Path)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    plan = configuration()
    rows = public_rows()
    lock = None
    if args.seed_file:
        if not args.lock:
            p.error("final evaluation requires a checkpoint lock")
        lock = json.loads(args.lock.read_text())
        if lock["config_sha256"] != sha(plan):
            raise ValueError("unexpected training configuration")
        test = release(args.seed_file)
        rows += test + paired_views(test)
    for seed in args.seeds or plan["seeds"]:
        score(args.directory, args.output / str(seed), rows, seed, plan, lock)


if __name__ == "__main__":
    main()
