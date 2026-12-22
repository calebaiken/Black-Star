"""Reproducible optimizer loop. A task supplies a scalar loss and validation metrics."""

import hashlib
import json
import math
import os
import platform
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class Settings:
    steps: int = 100
    batch: int = 16
    accumulate: int = 1
    clip: float = 1.0
    lr: float = 0.001
    schedule: str = "cosine"
    validate_every: int = 25
    patience: int = 0
    device: str = "cpu"
    precision: str = "float32"
    seed: int = 7

    def __post_init__(self):
        if (
            min(
                self.steps, self.batch, self.accumulate, self.validate_every, self.lr, self.clip
            )
            <= 0
            or self.patience < 0
            or not math.isfinite(self.lr)
            or not math.isfinite(self.clip)
        ):
            raise ValueError("invalid training budget")
        if self.schedule not in ("constant", "cosine") or self.precision not in (
            "float32",
            "float64",
        ):
            raise ValueError("unsupported schedule or precision")


def initialize(cfg):
    devices = {
        "cuda": torch.cuda.is_available(),
        "mps": torch.backends.mps.is_available(),
        "cpu": True,
    }
    name = next(k for k, v in devices.items() if v) if cfg.device == "auto" else cfg.device
    if not devices.get(name) or (name == "mps" and cfg.precision == "float64"):
        raise ValueError(f"unavailable device/precision: {name}/{cfg.precision}")
    if name == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.use_deterministic_algorithms(True)
    return torch.device(name)


def fingerprint(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update((json.dumps(asdict(row), sort_keys=True) + "\n").encode())
    return digest.hexdigest()


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def save(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    os.replace(temp, path)


def rng_state(device):
    rng = {"torch": torch.get_rng_state(), "python": random.getstate()}
    if device.type != "cpu":
        rng["accelerator"] = getattr(torch, device.type).get_rng_state()
    return rng


def restore(device, rng):
    torch.set_rng_state(rng["torch"])
    random.setstate(rng["python"])
    if device.type != "cpu":
        getattr(torch, device.type).set_rng_state(rng["accelerator"])


def fit(factory, task, cfg, directory, *, resume=False, stop_at=None):
    """Validate at update boundaries. Task state must be derivable from history and RNG.

    loss(model, indices) returns a mean loss and a supervised token count.
    validate(model) returns JSON metrics including 'loss' (smaller is better).
    stop_at simulates preemption without changing the training schedule.
    """
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "last.pt"
    if not resume and any(directory.iterdir()):
        raise FileExistsError(directory)
    device = initialize(cfg)
    model = factory().to(device=device, dtype=getattr(torch, cfg.precision))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.steps, eta_min=cfg.lr / 10)
        if cfg.schedule == "cosine"
        else torch.optim.lr_scheduler.ConstantLR(opt, factor=1)
    )
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    meta = {
        "settings": asdict(cfg),
        "task": task.metadata,
        "device": str(device),
        "parameters": params,
        "estimated_parameter_grad_adam_bytes": params
        * 4
        * next(model.parameters()).element_size(),
        "torch": str(torch.__version__),
        "python": platform.python_version(),
        "threads": torch.get_num_threads(),
    }
    log = {
        "meta": meta,
        "step": 0,
        "best_step": 0,
        "best_loss": float("inf"),
        "stale": 0,
        "seconds": 0.0,
        "tokens": 0,
        "history": [],
        "exposure": {},
    }
    if resume:
        state = load(path)
        log = state["log"]
        if log["meta"] != meta:
            raise ValueError("checkpoint environment, data or configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        restore(device, state["rng"])
    if cfg.patience and log["stale"] >= cfg.patience:
        return log
    start = time.perf_counter()
    elapsed = log["seconds"]
    for step in range(log["step"] + 1, min(stop_at or cfg.steps, cfg.steps) + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        mean = 0.0
        for _ in range(cfg.accumulate):
            indices = task.sample(step, cfg, log)
            loss, tokens = task.loss(model, indices)
            (loss / cfg.accumulate).backward()
            mean += loss.detach().item() / cfg.accumulate
            log["tokens"] += tokens
        # Independently optimized auxiliary heads may need separate clipping.
        if hasattr(model, "clip_gradients"):
            norm = model.clip_gradients(cfg.clip)
        else:
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg.clip, error_if_nonfinite=True
            )
        rate = opt.param_groups[0]["lr"]
        opt.step()
        if hasattr(task, "after_update"):
            task.after_update(model)
        scheduler.step()
        log["step"] = step
        entry = {"step": step, "gradient": norm.item(), "lr": rate, "train_loss": mean}
        log["history"].append(entry)
        check = step % cfg.validate_every == 0 or step == cfg.steps
        if check:
            with torch.no_grad():
                metrics = task.validate(model.eval())
            if not math.isfinite(metrics["loss"]):
                raise FloatingPointError("nonfinite validation loss")
            entry["validation"] = metrics
            if metrics["loss"] < log["best_loss"]:
                log.update(best_step=step, best_loss=metrics["loss"], stale=0)
                save(
                    directory / "best.pt",
                    {"model": model.state_dict(), "meta": meta, "step": step},
                )
            else:
                log["stale"] += 1
        if check or step == stop_at:
            seconds = elapsed + time.perf_counter() - start
            log.update(seconds=seconds, tokens_per_second=log["tokens"] / seconds)
            save(
                path,
                {
                    "log": log,
                    "model": model.state_dict(),
                    "optimizer": opt.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "rng": rng_state(device),
                },
            )
            history = directory / "history.tmp"
            history.write_text(json.dumps(log, indent=2) + "\n")
            os.replace(history, directory / "history.json")
            if cfg.patience and log["stale"] >= cfg.patience:
                break
    return log
