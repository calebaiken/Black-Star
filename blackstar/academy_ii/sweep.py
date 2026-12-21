"""Sequential fresh processes for comparable per-fit memory high-water marks."""

import argparse
import subprocess
import sys
import time
from pathlib import Path

from ..generalization.manifest import file_sha
from ..generalization.partition import write
from .config import grid, read, settings


def sweep(directory, resume=False):
    config = settings()
    run_grid(directory, resume, config, grid(config), "blackstar.academy_ii.train")


def run_grid(directory, resume, config, cells, worker, *, publish=write):
    """Keep first results intact and use a fresh process per fit."""
    directory = Path(directory)
    if resume:
        if read(directory / "plan.json") != config:
            raise ValueError("experiment configuration changed")
        if (directory / "finished.json").exists():
            raise FileExistsError("sweep already finished")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        publish(directory / "plan.json", config)
    start = time.perf_counter()
    skipped = []
    for method, seed in cells:
        dest = directory / f"{method}-{seed}"
        cmd = [
            sys.executable,
            "-m",
            worker,
            str(dest),
            "--method",
            method,
            "--seed",
            str(seed),
        ]
        if resume and dest.exists():
            if (dest / "fit.json").is_file():
                entry = read(dest / "fit.json")
                for label, expected in entry["checkpoints"].items():
                    if file_sha(dest / f"{label}.pt") != expected["file_sha256"]:
                        raise ValueError(f"checkpoint changed: {dest}")
                skipped.append(dest.name)
                continue
            cmd.append("--resume")
        subprocess.run(cmd, check=True)
    publish(
        directory / "finished.json",
        {
            "elapsed_this_invocation": time.perf_counter() - start,
            "skipped": skipped,
            "fits": len(cells),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    sweep(args.directory, args.resume)
