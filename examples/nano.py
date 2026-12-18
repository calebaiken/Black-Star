"""Train from scratch, reload on CPU, and score greedy exact matches."""

import argparse
import json
from pathlib import Path

import torch

from blackstar.academy import problems
from blackstar.nano import CONFIG, T, evaluate, load, train


def run(output, steps=1200, seed=7, schedule="mixed"):
    output.mkdir(exist_ok=True, parents=True)
    rows = problems()
    train_rows = [r for r in rows if r.split == "train"]
    model, history = train(train_rows, steps, seed, schedule=schedule)
    meta = {
        "config": CONFIG,
        "seed": seed,
        "steps": steps,
        "schedule": schedule,
        "tokenizer": T.VERSION,
        "train_count": len(train_rows),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": str(torch.__version__),
    }
    path = output / "nano.pt"
    torch.save(dict(**meta, state_dict=model.state_dict()), path)
    score(path, rows, meta, history, output / "metrics.json")


def score(path, rows, meta, history, destination):
    restored = load(path)
    report = dict(**meta, history=history)
    for split in ("train", "test", "challenge", "extrapolation"):
        report[split] = evaluate(restored, [r for r in rows if r.split == split])
        print(split, report[split], flush=True)
    destination.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs/nano"))
    parser.add_argument("--schedule", choices=["mixed", "curriculum"], default="mixed")
    torch.set_num_threads(2)
    run(**vars(parser.parse_args()))
