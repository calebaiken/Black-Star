"""Secondary development-panel ablation of all five score components."""

import argparse
from dataclasses import asdict, replace
from pathlib import Path

import torch

from ..geometry.records import publish, read
from .domains import partitions
from .model import ScoreWeights
from .study import MODES, SEEDS, evaluate, load_fit, summarize


def run(fits, out):
    torch.set_num_threads(1)
    manifest = read(fits / "manifest.json")
    if manifest["stage"] != "final":
        raise ValueError("use the registered final training checkpoints")
    out.mkdir(parents=True, exist_ok=False)
    all_on = ScoreWeights(1, 0.02, 1, 0.1, 0.1)
    variants = {
        "all": all_on,
        **{f"omit_{k}": replace(all_on, **{k: 0}) for k in asdict(all_on)},
    }
    receipt = {}
    for domain in ("A", "B"):
        data = partitions(domain)
        archive = [set(c.truth.terms) for c in data["train"]]
        for seed in SEEDS:
            model = load_fit(fits / f"{domain}-{seed}-combined.pt")
            for name, weights in variants.items():
                rows = [
                    evaluate(c, "combined", mode, seed, model, archive, False, weights, False)
                    for mode in MODES
                    for c in data["development"]
                ]
                receipt[f"{domain}-{seed}-{name}"] = summarize(rows)
                publish(out / f"{domain}-{seed}-{name}.json.gz", rows)
    publish(out / "summary.json.gz", receipt)
    publish(
        out / "manifest.json",
        {
            "panel": "development",
            "arms": {n: asdict(w) for n, w in variants.items()},
            "source_fit_manifest": manifest,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fits", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.fits, args.out)
