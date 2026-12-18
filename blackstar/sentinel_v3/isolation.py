"""Optional isolated checking for untrusted JSON claims, with a wall-clock limit."""

import json
import math
import subprocess
import sys
from pathlib import Path

from .types import Outcome, Report

MAX_BYTES = 65536


def _stop(detail):
    return Report(
        Outcome.INCONCLUSIVE,
        "isolation",
        detail,
        obligations=("reduce the claim or inspect the worker limits",),
    ).to_dict()


def isolated(claim, timeout=15.0):
    """Only use a fresh interpreter and JSON pipes. No unpickling or shell interpolation."""
    if not math.isfinite(timeout) or not 0 < timeout <= 120:
        raise ValueError("timeout must be in (0,120]")
    try:
        data = json.dumps(claim, allow_nan=False).encode()
    except (TypeError, ValueError, RecursionError):
        return _stop("invalid JSON")
    if len(data) > MAX_BYTES:
        return _stop("claim exceeds byte limit")
    try:
        completed = subprocess.run(
            [sys.executable, "-m", "blackstar.sentinel_v3.isolation"],
            input=data,
            capture_output=True,
            timeout=timeout,
            check=True,
        )
        return json.loads(completed.stdout)
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, json.JSONDecodeError):
        return _stop("worker failed or exceeded the time or memory budget")


def worker():
    from . import check

    if sys.platform.startswith("linux"):
        import os
        import resource

        # Keep the imported runtime's existing virtual mappings. Cap additional allocations.
        size = int(Path("/proc/self/statm").read_text().split()[0]) * os.sysconf("SC_PAGE_SIZE")
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        bound = size + (512 << 20)
        for limit in (soft, hard):
            if limit != resource.RLIM_INFINITY:
                bound = min(limit, bound)
        resource.setrlimit(resource.RLIMIT_AS, (bound, hard))
    data = sys.stdin.buffer.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        return _stop("claim exceeds byte limit")
    return check(json.loads(data)).to_dict()


if __name__ == "__main__":
    print(json.dumps(worker(), allow_nan=False))
