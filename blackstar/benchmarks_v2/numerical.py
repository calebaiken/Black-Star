"""Recheck time and grid refinement for the previously published benchmark families."""

import argparse
import json
import time
from pathlib import Path

import torch

from ..generalization.partition import write
from .chaos import study
from .quantum import quantum_study
from .spectral import field_study

CONFIG = Path("configs/validation.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    cfg = json.loads(CONFIG.read_text())
    record = {}
    for name, run in (("fields", field_study), ("quantum", quantum_study), ("chaos", study)):
        start = time.perf_counter()
        result = run(cfg[name])
        elapsed = time.perf_counter() - start
        record[name] = {"config": cfg[name], "results": result, "seconds": elapsed}
        print(name, round(elapsed, 3), flush=True)
    write(args.output, record)


if __name__ == "__main__":
    main()
