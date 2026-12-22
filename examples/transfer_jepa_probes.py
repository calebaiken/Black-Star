"""Frozen H encoders and linear readouts under changed physical laws. No coefficient fitting on T."""

import argparse
from pathlib import Path

import numpy as np
import torch

from blackstar.composition.analysis import paired
from blackstar.composition.physics_data import decode_array, encode_array
from blackstar.generalization.partition import sha
from blackstar.geometry.data import starts
from blackstar.geometry.measure import accuracy
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import Study
from blackstar.jepa.diagnostics import LinearProbes, labels
from blackstar.jepa.harmonic import features, view
from blackstar.jepa.harmonic_score import path
from blackstar.jepa.score import Locked
from blackstar.jepa.training import Run, backbone

SOURCES = ("harmonic", "flow")
SYSTEMS = ("duffing", "damped", "driven")
ARMS = ("base", "joint")
PANELS = ("id", "scale")


def encode(x):
    return encode_array(x.detach().numpy())


@torch.no_grad()
def predict(source, model, z, h, length):
    """No unseen system label, time, target or actual stiffness is used."""
    k = torch.ones_like(z[:, :1])
    latent = view(model)(features(source, z, k))
    states, _ = path(source, z, k, h, length, model, None)
    return {"states": encode(states), "codes": encode(latent)}


@torch.no_grad()
def study(archive: Path, output: Path):
    transfer, harmonic = Study("transfer"), Study("harmonic")
    stage = "confirm"
    run = Run(harmonic, stage)
    locked = Locked(run, archive / "harmonic" / stage, harmonic.root / stage)
    config = transfer.plan()
    inputs = transfer.data(stage, "inputs")
    seeds = run.plan["stages"][stage]["seeds"]
    h, steps = (config["clock"][key] for key in ("dt", "horizon"))
    if (h, steps) != tuple(run.plan["clock"][key] for key in ("dt", "horizon")):
        raise ValueError("incompatible clocks")
    if output.exists():
        raise FileExistsError(output)
    starts_by_system = {
        (sys, panel): starts(sys, inputs[sys][panel], 4)[1]
        for sys in SYSTEMS
        for panel in PANELS
    }
    probes, records = {}, []
    for source in SOURCES:
        train = run.datasets[source][0]
        targets = labels(train.start, None if source == "harmonic" else train.k)
        for seed in seeds:
            for arm in ARMS:
                key = source, seed, arm
                model = backbone(locked.model(f"{source}-{arm}", seed)).eval()
                embedding = view(model)(features(source, train.start, train.k))
                probes[key] = LinearProbes(embedding, targets)
                for (system, panel), z in starts_by_system.items():
                    records.append(
                        {
                            "source": source,
                            "seed": seed,
                            "arm": arm,
                            "system": system,
                            "panel": panel,
                            **predict(source, model, z, h, steps),
                        }
                    )
    raw = archive / "zero_update.json.gz"
    digest = sha(records)
    if not raw.exists():
        publish(raw, records)
    require_hash(read(raw), digest, "frozen predictions")
    truth = transfer.data(stage, "reference")
    samples = {}
    for item in records:
        src, seed, arm, sys, panel = (
            item[k] for k in ("source", "seed", "arm", "system", "panel")
        )
        probe = probes[src, seed, arm]
        z = starts_by_system[sys, panel]
        scores = probe.measure(decode_array(item["codes"]), labels(z, None, sys))
        scores["state_nrmse"] = accuracy(
            decode_array(item["states"]), decode_array(truth[sys][panel])
        )["state_nrmse"]
        for metric in (
            "state_nrmse",
            "probe_energy_mae",
            "probe_phase_chord",
            "probe_amplitude_mae",
        ):
            key = f"{src}.{sys}.{panel}.{metric}"
            samples.setdefault(key, {}).setdefault(arm, []).append(
                scores[metric].view(-1, 4).mean(1).tolist()
            )
    effects = {}
    for key, sample in samples.items():
        x, y = [np.array(sample[a]) for a in ARMS]
        effects[key] = {
            "base": float(x.mean()),
            "joint": float(y.mean()),
            "base_per_seed": x.mean(1).tolist(),
            "joint_per_seed": y.mean(1).tolist(),
            **paired(y - x, seeds, config["bootstrap"], higher=False),
        }
        del effects[key]["supported"]
    publish(
        output,
        {
            "predictions_sha256": digest,
            "inputs_sha256": sha(inputs),
            "reference_sha256": sha(truth),
            "training_sha256": locked.digest,
            "trajectories": sum(len(z) for z in starts_by_system.values()) * len(probes),
            "seeds": seeds,
            "effects": effects,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study(args.archive, args.output)
