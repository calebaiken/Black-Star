"""Freeze the development catalogue, actual minibatch banks and a fully paired grid."""

import argparse
import gzip
import json
import math
from pathlib import Path

from ...generalization.partition import sha, write
from ...training import fingerprint
from ..config import RECORDS, read
from ..config import settings as parent
from ..data import development
from ..schedule import bank, manifest
from . import VERSION

ROOT = Path("results/academy_ii_followup")
CONFIG = Path("configs/academy_ii_followup.json")


def configuration():
    cfg = parent()
    cfg["followup"] = read(CONFIG)
    return cfg


def settings():
    cfg = configuration()
    if (
        cfg["followup"]["study"] != VERSION
        or sha(cfg) != read(ROOT / "design.json")["config_sha256"]
    ):
        raise ValueError("registered follow-up settings changed")
    return cfg


def decoders(cfg):
    f = cfg["followup"]
    return [
        f"{a}_{order}_{profile}"
        for a in f["architectures"]
        for order in f["orders"]
        for profile in f["profiles"]
    ]


def components(cfg):
    f = cfg["followup"]
    return ["reader_" + r for r in f["readers"]] + ["units_" + r for r in f["arithmetic"]]


def grid(cfg):
    return [
        (name, seed)
        for seed in cfg["followup"]["seeds"]
        for name in decoders(cfg) + components(cfg)
    ]


def rates(steps, profile):
    if profile["schedule"] == "constant":
        return [profile["lr"]] * steps
    if profile["schedule"] != "cosine":
        raise ValueError("unregistered learning rate policy")
    initial = profile["lr"]
    return [initial * (0.55 + 0.45 * math.cos(math.pi * i / steps)) for i in range(steps)]


def create():
    cfg = configuration()
    f = cfg["followup"]
    dev = development(cfg["development_seed"])
    train = [r for r in dev if r.split == "train"]
    if fingerprint(dev) != read(RECORDS / "dataset.json")["development_sha256"]:
        raise ValueError("original development rows changed")
    steps, batch = cfg["decoder"]["steps"], cfg["decoder"]["batch"]
    fixed = {str(s): bank(train, s, steps, batch) for s in f["seeds"]}
    plans = [manifest(train, s, steps, batch) for s in f["seeds"]]
    if plans[:3] != read(RECORDS / "exposure.json"):
        raise ValueError("first three seeds differ from Academy II")
    integrals = {k: math.fsum(rates(steps, p)) for k, p in f["profiles"].items()}
    if not math.isclose(integrals["flat"], integrals["cosine"], rel_tol=1e-12):
        raise ValueError("rate areas differ")
    design = {
        "version": VERSION,
        "config_sha256": sha(cfg),
        "grid_sha256": sha(grid(cfg)),
        "fits": len(grid(cfg)),
        "development_sha256": fingerprint(dev),
        "training_ids_sha256": sha([r.id for r in train]),
        "bank_sha256": sha(fixed),
        "exposure_sha256": sha(plans),
        "sums_of_rates": integrals,
    }
    return design, {"banks": fixed, "plans": plans}


def banks(directory=ROOT):
    design = read(directory / "design.json")
    stored = json.loads(gzip.decompress((directory / "exposure.json.gz").read_bytes()))
    if (
        sha(stored["banks"]) != design["bank_sha256"]
        or sha(stored["plans"]) != design["exposure_sha256"]
    ):
        raise ValueError("batch commitment changed")
    return stored


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    out = p.parse_args().directory
    d, payload = create()
    out.mkdir(parents=True, exist_ok=False)
    write(out / "design.json", d)
    with (out / "exposure.json.gz").open("xb") as stream:
        stream.write(
            gzip.compress(
                json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(), mtime=0
            )
        )
    print(d)
