"""Sample the whole CLI process tree and terminate a bounded job on Windows or Linux."""

import os
import subprocess
import sys
import time
from uuid import uuid4

import psutil


def stop(process):
    try:
        parent = psutil.Process(process.pid)
        children = parent.children(recursive=True)
        parent.kill()
        for child in reversed(children):
            try:
                child.kill()
            except psutil.NoSuchProcess:
                pass
    except psutil.NoSuchProcess:
        pass
    process.wait()


def supervise(args, cfg, root):
    root.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    env = {
        **os.environ,
        "OMP_NUM_THREADS": str(cfg["threads"]),
        "OPENBLAS_NUM_THREADS": str(cfg["threads"]),
        "MKL_NUM_THREADS": str(cfg["threads"]),
        "CUDA_VISIBLE_DEVICES": "",
    }
    own = psutil.Process()
    child = subprocess.Popen([sys.executable, "-m", "blackstar.discovery.cli", *args], env=env)
    peak_tree = peak_one = peak_used = 0
    clocks = {}
    count = 0
    status = "complete"
    try:
        while True:
            total = 0
            for p in [own, *own.children(recursive=True)]:
                try:
                    mem = p.memory_info()
                    total += mem.rss
                    peak_one = max(peak_one, mem.rss, getattr(mem, "peak_wset", 0))
                    t = p.cpu_times()
                    clocks[(p.pid, p.create_time())] = t.user + t.system
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            peak_tree = max(peak_tree, total)
            host = psutil.virtual_memory()
            peak_used = max(peak_used, host.total - host.available)
            count += 1
            if total > cfg["memory_limit"] * 2**20:
                status = "memory_limit"
            elif time.perf_counter() - start >= cfg["max_runtime"]:
                status = "timeout"
            if status != "complete":
                stop(child)
                break
            if child.poll() is not None:
                status = "complete" if child.returncode == 0 else "worker_error"
                break
            time.sleep(0.05)
    finally:
        if child.poll() is None:
            stop(child)
        record = {
            "status": status
            if child.returncode == 0 or status != "complete"
            else "interrupted",
            "command": args,
            "elapsed_s": time.perf_counter() - start,
            "sampled_cpu_s": sum(clocks.values()),
            "sampled_peak_tree_mib": peak_tree / 2**20,
            "sampled_peak_process_mib": peak_one / 2**20,
            "host_total_mib": host.total / 2**20,
            "sampled_peak_host_used_mib": peak_used / 2**20,
            "sample_count": count,
            "interval_s": 0.05,
            "memory_limit_mib": cfg["memory_limit"],
            "platform": sys.platform,
        }
        from ..geometry.records import publish

        publish(root / ("resources-" + uuid4().hex + ".json"), record)
    if status != "complete":
        raise SystemExit(f"{status}; durable progress in {root}")
