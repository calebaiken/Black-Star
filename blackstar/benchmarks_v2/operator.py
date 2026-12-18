"""One-step field maps, trained on independently drawn functions on one grid."""

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn

from ..fields import DeepONet
from ..generalization.manifest import file_sha
from ..generalization.partition import sha, write
from ..generalization.train import digest_weights
from ..operators import FourierOperator1d
from ..training import load, save
from .functions import data, draw
from .numerical import CONFIG

VERSION = "periodic-evolution-1"


def configuration():
    return json.loads(CONFIG.read_text())["operators"]


class FieldStep(nn.Module):
    """Input [batch, grid] with diffusivity [batch, 1]. Periodic on [0,2pi)."""

    def __init__(self, method, sensors=32):
        super().__init__()
        self.method = method
        self.sensors = sensors
        if method == "fourier":
            self.model = FourierOperator1d(inputs=2, width=16, modes=10, layers=3)
        elif method == "branch_trunk":
            self.model = DeepONet(sensors + 1, coordinates=2, rank=48, width=64)
        else:
            raise ValueError("unsupported field model")

    def forward(self, x, nu):
        if x.ndim != 2 or nu.shape != (x.size(0), 1) or x.size(1) % self.sensors:
            raise ValueError("expected batched fields with aligned sensors")
        scaled = nu / 0.2
        if self.method == "fourier":
            return self.model(torch.stack((x, scaled.expand_as(x)), -1)).squeeze(-1)
        n = x.size(1)
        coordinates = torch.arange(n, device=x.device, dtype=x.dtype) * (2 * math.pi / n)
        points = torch.stack((coordinates.sin(), coordinates.cos()), 1)
        samples = torch.cat((x[:, :: n // self.sensors], scaled), 1)
        return self.model(samples, points)


def restore(path):
    state = load(path)
    meta = state["meta"]
    if meta["version"] != VERSION:
        raise ValueError("unsupported operator version")
    model = FieldStep(meta["method"], meta["sensors"])
    model.load_state_dict(state["model"])
    if digest_weights(model) != meta["weights_sha256"]:
        raise ValueError("operator weight mismatch")
    return model.eval(), meta


def fit(path, cfg, system, method, seed):
    path.mkdir(parents=True, exist_ok=False)
    # Neither calibration nor evaluation is generated while fitting.
    tables = {}
    fingerprints = {}
    for i, split in enumerate(("train", "validation")):
        rows = draw(cfg[split], cfg["data_seed"] + i)
        x, nu, y, fingerprints[split] = data(cfg, system, split, rows, cfg["train_grid"])
        tables[split] = (x.float(), nu.float(), y[1].float())
    x, nu, y = tables["train"]
    vx, vnu, vy = tables["validation"]
    torch.manual_seed(seed)
    model = FieldStep(method, cfg["sensor_count"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, cfg["steps"], eta_min=cfg["lr"] / 10
    )
    rng = torch.Generator().manual_seed(seed)
    curve = []
    indices = []
    start = time.perf_counter()
    if len(x) % cfg["batch"]:
        raise ValueError("use complete training batches")
    for step in range(1, cfg["steps"] + 1):
        if not indices:
            indices = list(torch.randperm(len(x), generator=rng).split(cfg["batch"]))
        idx = indices.pop()
        model.train()
        loss = (model(x[idx], nu[idx]) - y[idx]).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        scheduler.step()
        if step % cfg["validate_every"] == 0 or step == cfg["steps"]:
            with torch.no_grad():
                error = model.eval()(vx, vnu) - vy
                curve.append(
                    {
                        "step": step,
                        "minibatch_mse": loss.item(),
                        "validation_rmse": error.square().mean().sqrt().item(),
                    }
                )
    meta = {
        "version": VERSION,
        "system": system,
        "method": method,
        "seed": seed,
        "config_sha256": sha(cfg),
        "datasets": fingerprints,
        "parameters": sum(p.numel() for p in model.parameters()),
        "sensors": cfg["sensor_count"],
        "step": cfg["steps"],
        "weights_sha256": digest_weights(model),
        "torch": str(torch.__version__),
    }
    elapsed = time.perf_counter() - start
    checkpoint = path / "model.pt"
    save(checkpoint, {"model": model.state_dict(), "meta": meta})
    restored, record = restore(checkpoint)
    with torch.no_grad():
        if record != meta or not torch.equal(model(vx, vnu), restored(vx, vnu)):
            raise ValueError("operator checkpoint changed validation predictions")
    write(
        path / "fit.json",
        {"seconds": elapsed, "meta": meta, "curve": curve, "file_sha256": file_sha(checkpoint)},
    )
    return elapsed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--system", choices=("heat", "burgers"))
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    cfg = configuration()
    if args.smoke:
        cfg.update(steps=3, train=32, validation=4, seeds=[7])
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    for system in [args.system] if args.system else cfg["systems"]:
        for seed in cfg["seeds"]:
            for method in cfg["methods"]:
                folder = args.root / system / f"{method}-{seed}"
                elapsed = fit(folder, cfg, system, method, seed)
                print(system, seed, method, round(elapsed, 3), flush=True)


if __name__ == "__main__":
    main()
