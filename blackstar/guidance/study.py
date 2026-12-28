"""Run the CPU mechanical study. Full optimizer sweeps stay outside CI."""

import argparse
import json
import time
from pathlib import Path

import torch

from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from ..generalization.train import digest_weights
from ..training import load, save
from .mechanics import SYSTEMS, training_data
from .models import METHODS, Transition
from .objectives import Objective, losses
from .reference import (
    angle_summary,
    diagnostics,
    references,
    rollout,
    tensor_hash,
    training_checks,
)

CONFIG = Path("configs/guidance.json")


def configuration(smoke=False):
    plan = json.loads(CONFIG.read_text())
    if tuple(plan["systems"]) != SYSTEMS or tuple(plan["methods"]) != METHODS:
        raise ValueError("configuration mismatch")
    if smoke:
        plan["training"].update(steps=4, batch=8)
        plan["evaluation"].update(phases=4, horizons=[1, 4, 8])
        plan["seeds"] = [7]
    return plan


def prepare(path, system, plan):
    path.mkdir(exist_ok=True, parents=True)
    key = sha(plan)
    if (path / "reference.pt").is_file():
        archive = load(path / "reference.pt")
        if archive["config"] != key or archive["system"] != system:
            raise ValueError("incompatible stored reference")
        rows = archive["states"]
        for split, values in rows.items():
            if tensor_hash(*values) != archive["records"][split]["sha256"]:
                raise ValueError("reference fingerprint mismatch")
    else:
        rows, records = references(system, plan["training"]["dt"], plan["evaluation"])
        archive = {"config": key, "system": system, "states": rows, "records": records}
        save(path / "reference.pt", archive)
    if not (path / "reference.json").exists():
        write(path / "reference.json", archive["records"])
    return rows


def restore(path):
    state = load(path)
    meta = state["meta"]
    model = Transition(meta["system"], meta["method"], meta["training"]["width"])
    model.load_state_dict(state["model"])
    if digest_weights(model) != meta["weights_sha256"]:
        raise ValueError("model fingerprint mismatch")
    return model.eval(), meta


def fit_one(path, system, method, seed, samples, tests, plan):
    path.mkdir(parents=True, exist_ok=False)
    cfg = plan["training"]
    h = cfg["dt"]
    torch.manual_seed(seed)
    model = Transition(system, method, cfg["width"])
    meta = {
        "system": system,
        "method": method,
        "seed": seed,
        "config_sha256": sha(plan),
        "training": cfg,
        "train_sha256": tensor_hash(*samples),
        "initial_sha256": digest_weights(model),
        "parameters": sum(p.numel() for p in model.parameters()),
        "torch": str(torch.__version__),
    }
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    objective = Objective(method, cfg["weight"])
    history = []
    start = time.perf_counter()
    for step, (t, z, y) in enumerate(zip(*samples), 1):
        pred = model(t, z, h)
        errors = losses(system, t, z, pred, y, h, scaled=method == "scaled")
        value, record = objective(errors, model.parameters())
        if not torch.isfinite(value):
            write(
                path / "failure.json",
                {"meta": meta, "step": step, "reason": "nonfinite objective"},
            )
            raise FloatingPointError(f"failed at {path}, update {step}")
        optimizer.zero_grad(set_to_none=True)
        value.backward()
        optimizer.step()
        history.append(record)
    duration = time.perf_counter() - start
    if len(history) != cfg["steps"]:
        raise ValueError("incomplete exposure")
    meta["weights_sha256"] = digest_weights(model)
    checkpoint = path / "model.pt"
    save(checkpoint, {"meta": meta, "model": model.state_dict()})
    loaded, restored = restore(checkpoint)
    with torch.no_grad():
        if meta != restored or not torch.equal(model(t, z, h), loaded(t, z, h)):
            raise ValueError("reloaded transition differs")
    start = time.perf_counter()
    metrics = {}
    for split, (t0, z0, truth) in tests.items():
        states = rollout(loaded, t0.float(), z0.float(), h, truth.size(1) - 1)
        metrics[split] = diagnostics(
            system, t0, states, truth, h, plan["evaluation"]["horizons"], loaded
        )
    evaluation = time.perf_counter() - start
    write(path / "trace.json", history)
    result = {
        "meta": meta,
        "checkpoint_sha256": file_sha(checkpoint),
        "trace_sha256": sha(history),
        "fit_seconds": duration,
        "rollout_seconds": evaluation,
        "evaluation": metrics,
        "gradients": angle_summary(history),
        "first_mse": history[0]["mse"],
        "last_mse": history[-1]["mse"],
    }
    write(path / "summary.json", result)
    return result


def run_system(root, system, plan, seeds, methods, resume=False):
    cfg = plan["training"]
    path = root / system
    tests = prepare(path, system, plan)
    print("checked reference", system, flush=True)
    for seed in seeds:
        data = training_data(system, seed, cfg)
        checks = training_checks(system, data, cfg["dt"])
        fingerprint = path / f"training-{seed}.json"
        if fingerprint.is_file():
            if checks != json.loads(fingerprint.read_text()):
                raise ValueError("training inputs changed")
        else:
            write(fingerprint, checks)
        for method in methods:
            folder = path / f"{method}-{seed}"
            summary = folder / "summary.json"
            if resume and summary.exists():
                item = json.loads(summary.read_text())
                if (
                    item["meta"]["config_sha256"] != sha(plan)
                    or item["meta"]["train_sha256"] != checks["sha256"]
                    or item["checkpoint_sha256"] != file_sha(folder / "model.pt")
                    or item["trace_sha256"]
                    != sha(json.loads((folder / "trace.json").read_text()))
                ):
                    raise ValueError("existing fit or trace changed")
                continue
            result = fit_one(folder, system, method, seed, data, tests, plan)
            print(system, seed, method, round(result["fit_seconds"], 3), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--systems", choices=SYSTEMS, nargs="+")
    p.add_argument("--methods", choices=METHODS, nargs="+")
    p.add_argument("--seeds", type=int, nargs="+")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    plan = configuration(args.smoke)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    seeds = args.seeds or plan["seeds"]
    if not set(seeds) <= set(plan["seeds"]):
        p.error("unregistered seeds")
    for system in args.systems or SYSTEMS:
        run_system(args.directory, system, plan, seeds, args.methods or METHODS, args.resume)


if __name__ == "__main__":
    main()
