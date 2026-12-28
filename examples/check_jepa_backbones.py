"""Replay plain JEPA exports from public inputs and trusted digests without training data."""

import argparse
import hashlib
from importlib import import_module
from io import BytesIO
from pathlib import Path

import torch

from blackstar.generalization.partition import sha
from blackstar.generalization.train import digest_weights
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import STUDIES, Study
from blackstar.training import load


def forecasts(directory, study, stage, trusted, inputs):
    """Check weights against the public commitment, then yield ungraded predictions."""
    plan = study.plan()
    torch.set_num_threads(plan["threads"])
    models = import_module(f"blackstar.jepa.{study.name}")
    scoring = import_module(f"blackstar.jepa.{study.name}_score")
    names = {
        f"{system}-joint-{seed}": system
        for system in plan["systems"]
        for seed in plan["stages"][stage]["seeds"]
    }
    if set(names) != set(trusted) or {p.stem for p in directory.glob("*.pt")} != set(names):
        raise ValueError("expected the complete plain model grid")
    for name, system in names.items():
        info = trusted[name]
        raw = (directory / f"{name}.pt").read_bytes()
        if hashlib.sha256(raw).hexdigest() != info["deployment_file_sha256"]:
            raise ValueError(f"unrecognized weight file {name}")
        spec = plan["systems"][system]
        net = models.build(system, spec).to(dtype=getattr(torch, plan["training"]["precision"]))
        net.load_state_dict(load(BytesIO(raw)), strict=True)
        net.eval()
        if (
            digest_weights(net) != info["model_sha256"]
            or sum(p.numel() for p in net.parameters()) != info["parameters"]
        ):
            raise ValueError(f"wrong backbone {name}")
        outputs = {
            panel: scoring.infer(plan, stage, system, rows, net, None)
            for panel, rows in inputs[spec["input"]].items()
        }
        if len(outputs) != info["panels"] or any(
            "predicted" in out["codes"] for out in outputs.values()
        ):
            raise ValueError(f"unexpected inference path for {name}")
        yield name, outputs


def verify(directory, study, stage, trusted):
    """An exact check on every complete model output including its latent activations."""
    inputs = study.data(stage, "inputs")
    panels = 0
    for name, outputs in forecasts(directory, study, stage, trusted, inputs):
        require_hash(outputs, trusted[name]["predictions_without_head_sha256"], name)
        panels += len(outputs)
    return {
        "models": len(trusted),
        "matched_panels": panels,
        "confirmed_inputs_sha256": sha(inputs),
        "trusted_manifest_sha256": sha(trusted),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="root containing the three plain exports")
    parser.add_argument("--output", type=Path, help="optional new receipt under runs/")
    args = parser.parse_args()
    index = read(Path("results/jepa/deployment.json"))
    report = {}
    for name in STUDIES:
        report[name] = verify(args.directory / name, Study(name), "confirm", index[name])
        print(name, report[name]["models"], "models,", report[name]["matched_panels"], "panels")
    if args.output:
        publish(args.output, report)
