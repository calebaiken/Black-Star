"""Measure the registered final conjecture study and compare its receipts with Linux."""

import argparse
import csv
import ctypes
import gzip
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST = ROOT / "results/conjecture/first"
LINUX_RESOURCES = FIRST.parent / "linux_qualification.json"
MIB = 2**20
PERIOD = 0.5


def read_json(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


class MemoryStatus(ctypes.Structure):
    # MEMORYSTATUSEX uses two DWORDs and seven unsigned 64-bit counters on both Win32 and Win64.
    _fields_ = [
        ("length", ctypes.c_uint32),
        ("load", ctypes.c_uint32),
        *(
            (name, ctypes.c_uint64)
            for name in (
                "total",
                "available",
                "page_total",
                "page_free",
                "virtual",
                "virtual_free",
                "extended",
            )
        ),
    ]


@cache
def windows_memory_query():
    from ctypes import wintypes

    query = ctypes.WinDLL("kernel32", use_last_error=True).GlobalMemoryStatusEx
    query.argtypes = [ctypes.POINTER(MemoryStatus)]
    query.restype = wintypes.BOOL
    return query


def physical_memory():
    """Return OS-visible total and available physical bytes, including other processes."""
    if sys.platform == "win32":
        status = MemoryStatus()
        status.length = ctypes.sizeof(status)
        query = windows_memory_query()
        if not query(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        return status.total, status.available
    if sys.platform.startswith("linux"):
        lines = Path("/proc/meminfo").read_text().splitlines()
        fields = {
            k: int(v.split()[0]) * 1024
            for k, v in (line.split(":", 1) for line in lines)
            if k in {"MemTotal", "MemAvailable"}
        }
        return fields["MemTotal"], fields["MemAvailable"]
    raise OSError("Qualification requires native Windows or Linux")


def pin_study():
    """Restrict only the study process to one of its available logical CPUs."""
    if sys.platform == "win32":
        from ctypes import wintypes

        api = ctypes.WinDLL("kernel32", use_last_error=True)
        mask_type = ctypes.c_size_t
        allowed, system = mask_type(), mask_type()
        handle = wintypes.HANDLE(-1)  # Current process pseudo-handle.
        api.GetProcessAffinityMask.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(mask_type),
            ctypes.POINTER(mask_type),
        ]
        api.GetProcessAffinityMask.restype = wintypes.BOOL
        api.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, mask_type]
        api.SetProcessAffinityMask.restype = wintypes.BOOL
        if not api.GetProcessAffinityMask(handle, ctypes.byref(allowed), ctypes.byref(system)):
            raise ctypes.WinError(ctypes.get_last_error())
        mask = allowed.value & -allowed.value
        if not api.SetProcessAffinityMask(handle, mask):
            raise ctypes.WinError(ctypes.get_last_error())
        return mask.bit_length() - 1
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    return cpu


def study_worker(out):
    cpu = pin_study()
    from blackstar.conjecture.study import run

    write_json(out / "affinity.json", {"logical_cpu": cpu})
    run(out / "study", "final")


def sample_worker(out, module):
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        NUMEXPR_NUM_THREADS="1",
        PYTHONHASHSEED="314159",
        CUDA_VISIBLE_DEVICES="",
    )
    command = [sys.executable, "-m", module, "--worker", str(out)]
    started = datetime.now(timezone.utc).isoformat()
    clock = time.monotonic()
    with (out / "system-memory.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "elapsed_s",
                "phase",
                "total_physical_bytes",
                "available_physical_bytes",
                "used_physical_bytes",
            ]
        )
        samples = []

        def sample(phase):
            total, available = physical_memory()
            if not 0 <= available <= total or total == 0:
                raise ValueError("invalid system memory counters")
            used = total - available
            samples.append((total, used))
            writer.writerow([round(time.monotonic() - clock, 6), phase, total, available, used])
            f.flush()

        sample("before")
        with subprocess.Popen(command, cwd=ROOT, env=env) as process:
            try:
                while True:
                    try:
                        code = process.wait(timeout=PERIOD)
                        break
                    except subprocess.TimeoutExpired:
                        sample("running")
                sample("after")
                if code:
                    raise subprocess.CalledProcessError(code, command)
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()

    total, baseline = samples[0]
    peak = max(used for _, used in samples)
    processor = platform.processor()
    if sys.platform.startswith("linux"):
        processor = next(
            (
                line.split(":", 1)[1].strip()
                for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")
            ),
            processor,
        )
    resources = {
        "started_utc": started,
        "platform": platform.platform(),
        "processor": processor or platform.machine(),
        "logical_cpus_on_host": os.cpu_count(),
        "logical_cpu": read_json(out / "affinity.json")["logical_cpu"],
        "system_total_mib": total / MIB,
        "system_baseline_used_mib": baseline / MIB,
        "system_peak_used_mib": peak / MIB,
        "system_end_used_mib": samples[-1][1] / MIB,
        "system_peak_above_baseline_mib": (peak - baseline) / MIB,
        "system_min_available_mib": min(t - u for t, u in samples) / MIB,
        "sample_interval_s": PERIOD,
        "sample_count": len(samples),
    }
    if sys.platform == "win32":
        resources["windows_build"] = sys.getwindowsversion().build
    return resources


def measure(out):
    host = sample_worker(out, "examples.qualify_conjecture")
    outcome = read_json(out / "study/outcome.json")
    manifest = read_json(out / "study/manifest.json")
    resources = {
        **host,
        "study_revision": manifest["revision"],
        "python": manifest["python"],
        "torch": manifest["torch"],
        "numpy": manifest["numpy"],
        "split_digest": manifest["split_digest"],
        "rows": outcome["rows"],
        "elapsed_s": outcome["elapsed_s"],
        "process_cpu_s": outcome["process_cpu_s"],
        "peak_process_mib": outcome["peak_process_mib"],
    }
    write_json(out / "resources.json", resources)
    return resources


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def scientific_comparison(receipt, replay):
    fits = read_json(receipt / "fits.json.gz")
    rows = read_json(receipt / "trials.json.gz")
    # The Linux wheel receipt sorted the raw per-fit filenames, keeping file contents in order.
    rows.sort(key=lambda r: f"{r['domain']}-{r['seed']}-{r['method']}.json.gz")
    counts, clock = [], []
    for row in rows:
        if row["budget"] == "clock":
            clock.append([row[k] for k in ("domain", "key", "mode", "method", "seed", "hit")])
        else:
            del row["elapsed_s"], row["proposal_s"]
            for p in row["proposals"]:
                del p["elapsed_s"]
            counts.append(row)
    fields = {
        "weights": [f["weights"] for f in fits],
        "diagnostics": [f["diagnostics"] for f in fits],
        "count": counts,
        "clock": clock,
    }
    result = {}
    for k, values in fields.items():
        current = digest(values)
        reference = replay[k]["repeat_sha256"]
        result[k] = {
            "records": len(values),
            "sha256": current,
            "linux_replay_sha256": reference,
            "exact_match": len(values) == replay[k]["records"] and current == reference,
        }
    return result


METRICS = {
    "elapsed_s": "Study elapsed (s)",
    "process_cpu_s": "Study process CPU (s)",
    "peak_process_mib": "Peak process resident memory (MiB)",
    "system_total_mib": "OS-visible physical RAM (MiB)",
    "system_baseline_used_mib": "System RAM used before launch (MiB)",
    "system_peak_used_mib": "Sampled peak system RAM used (MiB)",
    "system_peak_above_baseline_mib": "Peak above starting system use (MiB)",
    "system_min_available_mib": "Minimum sampled available RAM (MiB)",
}


def compare(out, local, instrumented):
    replay = read_json(FIRST / "wheel_replay.json")
    original = {
        "elapsed_s": replay["repeat_seconds"],
        "peak_process_mib": replay["repeat_peak_mib"],
    }
    manifest = read_json(FIRST / "manifest.json")
    if manifest["split_digest"] != local["split_digest"] or local["rows"] != 3072:
        raise ValueError("final panel differs from the archived Linux study")
    if instrumented and instrumented["split_digest"] != local["split_digest"]:
        raise ValueError("instrumented Linux panel mismatch")
    evidence = scientific_comparison(out / "receipt", replay)

    def decisions(folder):
        return {
            k: v["passes"] for k, v in read_json(folder / "outcome.json")["decisions"].items()
        }

    criteria = decisions(out / "receipt")
    linux_criteria = decisions(FIRST)  # The wheel replay reproduced the registered decisions.
    metrics = {}
    lines = [
        "# Conjecture Lab qualification",
        "",
        f"This run used {local['platform']}.",
        "",
        "| Measurement | Local | Archived Linux wheel | Instrumented Linux | Local minus instrumented |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, label in METRICS.items():
        ref = instrumented.get(k)
        delta = None if ref is None else local[k] - ref
        values = (local[k], original.get(k), ref, delta)
        metrics[k] = dict(
            zip(
                ("local", "linux_wheel", "instrumented_linux", "delta_from_instrumented"),
                values,
            )
        )
        metrics[k]["delta_from_linux_wheel"] = local[k] - original[k] if k in original else None
        lines.append(
            "| "
            + label
            + " | "
            + " | ".join("unrecorded" if v is None else f"{v:.2f}" for v in values)
            + " |"
        )
    lines.extend(
        [
            "",
            "System RAM includes other processes and the OS. Its peak is sampled every 0.5 s.",
            "",
            (
                "Relative to the archived wheel, local study elapsed time differed by "
                f"{metrics['elapsed_s']['delta_from_linux_wheel']:+.2f} s and peak process memory by "
                f"{metrics['peak_process_mib']['delta_from_linux_wheel']:+.2f} MiB."
            ),
            "",
            "| Exact comparison with archived Linux wheel | Records | Whole-group result |",
            "|---|---:|---|",
        ]
    )
    for k, label in (
        ("weights", "Fitted weight digests"),
        ("diagnostics", "Representation diagnostics"),
        ("count", "Candidate-budget records excluding timing"),
        ("clock", "50 ms hit decisions"),
    ):
        v = evidence[k]
        lines.append(
            f"| {label} | {v['records']} | {'match' if v['exact_match'] else 'different'} |"
        )
    lines.extend(["", "| Registered criterion | Local | Linux replay |", "|---|---|---|"])
    for k in sorted(criteria):
        lines.append(f"| {k} | {criteria[k]} | {linux_criteria[k]} |")
    report = {
        "metrics": metrics,
        "linux_wheel_commit": replay["measured_commit"],
        "instrumented_linux_commit": instrumented.get("study_revision"),
        "replay": evidence,
        "local_criteria": criteria,
        "linux_criteria": linux_criteria,
    }
    write_json(out / "comparison.json", report)
    with (out / "comparison.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--output", type=Path, help="fresh directory for this run")
    group.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        study_worker(args.worker)
        return
    if args.output is None:
        parent = ROOT / "runs/conjecture"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="qualification-", dir=parent))
    else:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    print(f"Qualification output: {out}", flush=True)
    print("Measuring the three-seed final study on one logical CPU...", flush=True)
    local = measure(out)
    print("Study measurements saved. Regrading the local receipts...", flush=True)
    # Regrade and replay comparisons are outside every study resource measurement.
    subprocess.run(
        [
            sys.executable,
            "-m",
            "blackstar.conjecture.review",
            str(out / "receipt"),
            "--from-run",
            str(out / "study"),
            "--regrade",
        ],
        cwd=ROOT,
        check=True,
    )
    compare(out, local, read_json(LINUX_RESOURCES) if LINUX_RESOURCES.exists() else {})


if __name__ == "__main__":
    main()
