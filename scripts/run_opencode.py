"""Supervise one OpenCode CPU worker, including startup and interpreter shutdown."""

import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


def _sample(root):
    total = 0
    for process in [root, *root.children(recursive=True)]:
        try:
            total += process.memory_info().rss
        except psutil.NoSuchProcess:
            continue
    return total


def supervise(command, *, timeout=3600, limit_mib=2560):
    """Bound a run without turning a timeout, monitoring error or crash into a score."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        env[key] = "2"
    start = time.monotonic()
    peak = 0
    worker = subprocess.Popen(command, env=env)
    try:
        root = psutil.Process(worker.pid)
        while worker.poll() is None:
            try:
                peak = max(peak, _sample(root))
            except psutil.NoSuchProcess:
                return worker.wait(timeout=2)
            if peak > limit_mib * 1024**2:
                raise MemoryError(f"process tree exceeded {limit_mib} MiB")
            if time.monotonic() - start >= timeout:
                raise TimeoutError(f"worker exceeded {timeout}s")
            time.sleep(0.05)
        return worker.returncode
    finally:
        if worker.poll() is None:
            try:
                for child in psutil.Process(worker.pid).children(recursive=True):
                    try:
                        child.kill()
                    except psutil.NoSuchProcess:
                        continue
            finally:
                worker.kill()
                worker.wait()
        print(
            f"OpenCode worker exit={worker.returncode} wall={time.monotonic() - start:.2f}s sampled_tree_peak={peak / 1024**2:.2f} MiB",
            file=sys.stderr,
        )


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    result = supervise(
        [sys.executable, "-u", "-m", "blackstar.skills.experiments", *sys.argv[1:]]
    )
    # Some platforms truncate native exception codes when exiting Python.
    raise SystemExit(result if 0 <= result <= 255 else 1)
