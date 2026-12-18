"""Run the three CPU pilots. No experimental input is used."""

import argparse
import json
import time
from pathlib import Path

import numpy
import scipy

from ..generalization.partition import sha
from ..generalization.report import compact
from . import lifetime, orbits, waveform

CONFIG = Path("configs/pilots.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    cfg = json.loads(CONFIG.read_text())
    result = {
        "config": cfg,
        "config_sha256": sha(cfg),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
    }
    for name, module in (("orbit", orbits), ("lifetime", lifetime), ("waveform", waveform)):
        start = time.perf_counter()
        result[name] = module.study(cfg[name])
        result[f"{name}_seconds"] = time.perf_counter() - start
    compact(args.output, result)


if __name__ == "__main__":
    main()
