"""Compare local CPU redraws with the committed periodic functions and noise.

Fresh random coefficients are diagnostic only. The original SHA-256 checks
on the data consumed by training and evaluation are unconditional.
"""

import argparse
import json
from pathlib import Path

import torch

from blackstar.benchmarks_v2.functions import (
    BASE_SPLITS,
    COMMITMENT,
    draw,
    noise_draw,
    partitions,
)
from blackstar.benchmarks_v2.operator import VERSION, configuration
from blackstar.generalization.partition import sha, write
from blackstar.guidance.reference import tensor_hash


def difference(original, regenerated):
    if any(
        x.shape != y.shape or x.dtype != y.dtype
        for x, y in zip(original, regenerated, strict=True)
    ):
        raise ValueError("different arrays")
    errors = [(x - y).abs() for x, y in zip(original, regenerated)]
    a, b = tensor_hash(*original), tensor_hash(*regenerated)
    return {
        "original_sha256": a,
        "generated_sha256": b,
        "identical": a == b,
        "changed": sum(int(d.count_nonzero()) for d in errors),
        "max_absolute_change": max(d.max().item() for d in errors),
    }


def audit():
    cfg = configuration()
    rows = partitions(cfg)
    if json.loads(COMMITMENT.read_text()) != {
        "config_sha256": sha(cfg),
        "version": VERSION,
        "functions": {k: v.fingerprint() for k, v in rows.items()},
    }:
        raise ValueError("original operator commitment mismatch")

    def arrays(f):
        return f.coefficients, f.diffusivity, f.modes

    redrawn = {}
    for i, split in enumerate(BASE_SPLITS):
        fresh = draw(cfg[split], cfg["data_seed"] + i)
        redrawn[split] = difference(arrays(rows[split]), arrays(fresh))
    for n in cfg["grids"]:
        g = torch.Generator().manual_seed(cfg["data_seed"] + n)
        fresh = torch.randn((cfg["test"], n), dtype=torch.float64, generator=g)
        redrawn[f"noise_{n}"] = difference([noise_draw(cfg, cfg["test"], n)], [fresh])
    return {
        "cpu": torch.backends.cpu.get_cpu_capability(),
        "torch": str(torch.__version__),
        "inputs": redrawn,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--annotate", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    result = audit()
    if args.output:
        write(args.output, result)
    print(json.dumps(result, indent=2))
    if args.annotate:
        data = result["inputs"].values()
        changed = sum(v["changed"] for v in data)
        largest = max(v["max_absolute_change"] for v in data)
        print(
            f"::notice title=Frozen input audit::CPU {result['cpu']}. Verified original hashes. "
            f"Fresh local draws differ at {changed} entries, maximum absolute change {largest:.6g}."
        )
