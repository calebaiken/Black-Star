"""Frozen evaluation. Write predictions without scoring or selecting any model."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from . import VERSION
from .audit import audit, blind_rows, inventory, public_manifest
from .components import OPERATIONS, READERS
from .config import RECORDS, methods, read, settings
from .data import development
from .holdout import held_out
from .lock import load_lock, locked_model
from .predictions import Answer, generate, modular, oracle
from .train import peak_bytes

FIXED = ("symbolic", "parsed_exact", "affine", "product")
ROUTES = tuple(f"{p}_{op}" for p in ("parsed", *READERS) for op in ("exact", *OPERATIONS)) + (
    "affine",
    "product",
)


def methods_and_seeds(cfg):
    direct = [k for k in methods(cfg) if k not in READERS + OPERATIONS]
    return {
        k: ["fixed"] if k in FIXED else cfg["seeds"] for k in [*direct, "symbolic", *ROUTES]
    }


def external(path):
    path = Path(path).resolve()
    if path.is_relative_to(Path(__file__).resolve().parents[2]) or any(
        (p / ".git" / "HEAD").is_file() or (p / ".git").is_file() for p in (path, *path.parents)
    ):
        raise ValueError("blind inputs and outputs must stay outside any checkout")
    return path


def catalogue(archive, commitment):
    if public_manifest() != read(RECORDS / "dataset.json"):
        raise ValueError("registered public catalogue changed")
    archive = external(archive)
    author = Path("examples/academy_ii_blind.py").read_text(encoding="utf-8").encode()
    if (
        read(archive / "commitment.json") != commitment
        or hashlib.sha256(author).hexdigest() != commitment["author_sha256"]
    ):
        raise ValueError("blind author or commitment changed")
    blind = blind_rows(archive, commitment)
    public = held_out()
    all_rows = development() + public + blind
    capacity = audit(all_rows, final=True)
    return {"public": public, "blind": blind}, {"capacity": capacity, **inventory(all_rows)}


def eligible(method, rows):
    """Fixed routing from the requested task, without label or split lookup."""
    return [r for r in rows if r.prompt.startswith("diff ")] if method in ROUTES else rows


def record(path, rows, answers):
    if not rows or len(rows) != len(answers):
        raise ValueError("incomplete predictions")
    with path.open("xb") as f:
        for r, p in zip(rows, answers, strict=True):
            entry = {"id": r.id, **p.record()}
            f.write((json.dumps(entry, sort_keys=True, allow_nan=False) + "\n").encode())
    return file_sha(path)


def recover(path, digest, rows):
    if file_sha(path) != digest:
        raise ValueError("prediction bytes changed")
    answers = []
    with path.open(encoding="utf-8") as f:
        for line, r in zip(f, rows, strict=True):
            item = json.loads(line)
            if item.pop("id") != r.id:
                raise ValueError("prediction order changed")
            p = Answer.from_record(item)
            if p.record() != item:
                raise ValueError("unrecognized output fields")
            answers.append(p)
    return answers


def infer(rows, study, lock, cfg):
    """Only the prompt strings pass into the inference APIs."""
    prompts = [r.prompt for r in rows]
    derivatives = [p for p in prompts if p.startswith("diff ")]
    yield "symbolic", "fixed", [Answer(oracle(p)) for p in prompts]
    for seed in cfg["seeds"]:
        components = {}
        for name in methods(cfg):
            model = locked_model(study, name, seed, lock)
            if name in READERS + OPERATIONS:
                components[name] = model
            else:
                yield name, seed, generate(model, prompts)
        outputs = modular(derivatives, components, lock["control_weights"])
        if set(outputs) != set(ROUTES):
            raise ValueError("missing component crossing")
        for name, values in outputs.items():
            if name not in FIXED:
                yield name, seed, values
            elif seed == cfg["seeds"][0]:
                yield name, "fixed", values


def evaluate(study, lock_path, archive, public_output, blind_output, commitment_path):
    start = time.perf_counter()
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    torch.use_deterministic_algorithms(True)
    lock = load_lock(lock_path)
    commitment = read(commitment_path)
    paths = {"public": Path(public_output).resolve(), "blind": external(blind_output)}
    if any(p.exists() for p in paths.values()):
        raise FileExistsError("use two fresh output directories")
    if any(
        p.is_relative_to(q) for p, q in (tuple(paths.values()), tuple(reversed(paths.values())))
    ):
        raise ValueError("keep blind outputs separate")
    # Reject a partial/replaced grid before loading any external rows.
    for name, entry in lock["fits"].items():
        if (
            file_sha(Path(study) / name / "last.pt")
            != entry["checkpoints"]["last"]["file_sha256"]
        ):
            raise ValueError(f"changed checkpoint {name}")
    samples, counts = catalogue(archive, commitment)
    files = {}
    for kind, rows in samples.items():
        directory = paths[kind]
        directory.mkdir(parents=True, mode=0o700, exist_ok=False)
        files[kind] = {}
        for name, seed, answers in infer(rows, study, lock, cfg):
            filename = f"{name}-{seed}.jsonl"
            files[kind][filename] = record(directory / filename, eligible(name, rows), answers)
        if set(files[kind]) != filenames(cfg):
            raise ValueError("incomplete evaluation")
        print(kind, len(files[kind]), "prediction files", flush=True)
    meta = {
        "version": VERSION,
        "lock_sha256": sha(lock),
        "dataset_sha256": sha(read(RECORDS / "dataset.json")),
        "blind_commitment": commitment,
        "inventory": counts,
        "predictions": files,
        "elapsed_seconds": time.perf_counter() - start,
        "peak_process_bytes": peak_bytes(),
    }
    write(paths["public"] / "predictions.json", meta)
    return meta


def filenames(cfg):
    return {f"{m}-{s}.jsonl" for m, seeds in methods_and_seeds(cfg).items() for s in seeds}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("public_output", type=Path)
    p.add_argument("blind_output", type=Path)
    p.add_argument("--commitment", type=Path, default=RECORDS / "blind_commitment.json")
    args = p.parse_args()
    evaluate(
        args.study,
        args.lock,
        args.archive,
        args.public_output,
        args.blind_output,
        args.commitment,
    )
