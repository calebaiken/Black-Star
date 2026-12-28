"""Replay the registered five-seed panels and compare scientific receipts and host resources."""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.metadata import version
from pathlib import Path

from .qualify_conjecture import ROOT, pin_study, read_json, sample_worker, write_json

REFERENCE = ROOT / "results/conjecture/panels_v2"


def process_tree_clock():
    """Seconds of user + kernel CPU since process creation for this worker and its descendants."""
    if sys.platform.startswith("linux"):

        def cpu_seconds():
            times = os.times()
            return times.user + times.system + times.children_user + times.children_system

        return cpu_seconds
    from ctypes import wintypes

    # Assign the worker before spawning children. Windows 11 supports nested jobs.
    api = ctypes.WinDLL("kernel32", use_last_error=True)
    api.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    api.CreateJobObjectW.restype = wintypes.HANDLE
    api.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    api.AssignProcessToJobObject.restype = wintypes.BOOL

    class Accounting(ctypes.Structure):
        _fields_ = [
            (k, ctypes.c_int64) for k in ("user", "kernel", "period_user", "period_kernel")
        ] + [(k, wintypes.DWORD) for k in ("faults", "total", "active", "terminated")]

    api.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
    ]
    api.QueryInformationJobObject.restype = wintypes.BOOL
    job = api.CreateJobObjectW(None, None)
    if not job or not api.AssignProcessToJobObject(job, wintypes.HANDLE(-1)):
        raise ctypes.WinError(ctypes.get_last_error())

    def cpu_seconds():
        record = Accounting()
        if not api.QueryInformationJobObject(
            job, 1, ctypes.byref(record), ctypes.sizeof(record), None
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return (record.user + record.kernel) / 1e7

    return cpu_seconds


def measure_panels(out):
    clock = time.perf_counter()
    affinity = pin_study()
    tree_cpu = process_tree_clock()
    write_json(out / "affinity.json", {"logical_cpu": affinity})
    from blackstar.conjecture.panel_report import report
    from blackstar.conjecture.panel_run import evaluate_all, release_challenge, train_all
    from blackstar.conjecture.study import peak_mib

    study = out / "study"
    for stage in (train_all, release_challenge, evaluate_all, report):
        print(stage.__name__, flush=True)
        stage(REFERENCE, study)
    resources = read_json(study / "report/resources.json.gz")
    peak = max(
        peak_mib(),
        max(max(r["evaluation_peak_mib"], r["training_peak_mib"] or 0) for r in resources),
    )
    write_json(
        out / "workload.json",
        {
            "process_cpu_s": tree_cpu(),
            "elapsed_s": time.perf_counter() - clock,
            "peak_process_mib": peak,
        },
    )


def signatures(root):
    """One per-worker digest of ordered count-limited evidence, plus clock decisions."""
    from blackstar.conjecture.ir import identifier

    result = {}
    for f in sorted((root / "trials").glob("*.json.gz")):
        count = []
        clock = []
        for t in read_json(f):
            if t["cap"]:
                count.append([t["id"], [p[:8] for p in t["events"]], t["pool_scored"]])
            else:
                clock.append([t["id"], any(p[2] == "verified" for p in t["events"])])
        result[f.name] = {"count": identifier(count), "clock": identifier(clock)}
    return result


def compare(out, local):
    from blackstar.conjecture.ir import identifier

    study = out / "study"
    expected = read_json(REFERENCE / "replay_signatures.json")
    actual = signatures(study)
    write_json(out / "signatures.json", actual)
    if set(expected) != set(actual):
        raise ValueError("incomplete or different worker population")
    registered = read_json(REFERENCE / "fit-lock.json")
    seal = read_json(study / "fit-lock.json")
    if (
        registered["registration"] != seal["registration"]
        or registered["fits"].keys() != seal["fits"].keys()
    ):
        raise ValueError("registration or checkpoint population changed")
    trained = sum(
        r["weights"] == registered["fits"][k]["weights"] for k, r in seal["fits"].items()
    )
    s6 = read_json(study / "challenge.json")
    if identifier(s6["examples"]) != read_json(REFERENCE / "challenge.json")["examples_sha256"]:
        raise ValueError("post-freeze challenge differs from reference")
    result = {
        "fitted_weights_matched": trained,
        "fits": len(seal["fits"]),
        "worker_groups": len(actual),
        "count_evidence_matched": sum(
            expected[k]["count"] == v["count"] for k, v in actual.items()
        ),
        "clock_decisions_matched": sum(
            expected[k]["clock"] == v["clock"] for k, v in actual.items()
        ),
        "local_criteria": read_json(study / "report/outcome.json")["criteria"],
        "original_criteria": read_json(REFERENCE / "outcome.json")["criteria"],
    }
    ref = REFERENCE / "linux_replay.json"
    metrics = (
        "elapsed_s",
        "process_cpu_s",
        "peak_process_mib",
        "system_total_mib",
        "system_baseline_used_mib",
        "system_peak_used_mib",
        "system_min_available_mib",
    )
    linux = read_json(ref) if ref.exists() else {}
    result["resources"] = {
        k: {
            "local": local[k],
            "linux": linux.get(k),
            "local_minus_linux": local[k] - linux[k] if k in linux else None,
        }
        for k in metrics
    }
    linux_signatures = REFERENCE / "linux_replay_signatures.json"
    if linux_signatures.exists():
        other = read_json(linux_signatures)
        if actual.keys() != other.keys():
            raise ValueError("Linux replay population differs")
        result["matched_linux_replay_groups"] = {
            k: sum(v[k] == other[n][k] for n, v in actual.items()) for k in ("count", "clock")
        }
        result["linux_criteria"] = linux["criteria"]
    write_json(out / "comparison.json", result)
    lines = [
        "# Five-seed panel qualification",
        "",
        local["platform"],
        "",
        "| Measurement | Local | Linux replay | Difference |",
        "|---|---:|---:|---:|",
    ]
    for k, v in result["resources"].items():
        lines.append(
            "| "
            + k
            + " | "
            + " | ".join("unmeasured" if x is None else f"{x:.2f}" for x in v.values())
            + " |"
        )
    lines += [
        "",
        (
            f"Compared with the first evaluation, {trained}/{len(seal['fits'])} tensor digests matched. "
            f"Complete candidate-budget evidence matched in {result['count_evidence_matched']}/{len(actual)} worker groups. "
            f"Clock hit decisions matched in {result['clock_decisions_matched']}/{len(actual)} groups."
        ),
        "",
        "System RAM includes all applications and the operating system. Sampling interval is 0.5 seconds.",
        "",
        "The JSON comparison includes hypothesis decisions and available Linux replay group comparisons.",
    ]
    with (out / "comparison.md").open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(
        f"CPU {local['process_cpu_s']:.2f} s, peak process {local['peak_process_mib']:.1f} MiB, "
        f"peak host RAM {local['system_peak_used_mib']:.1f} MiB. Comparison saved to {out / 'comparison.json'}."
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    group.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.worker:
        measure_panels(args.worker)
        return
    if args.output:
        out = args.output.resolve()
        out.mkdir(parents=True, exist_ok=False)
    else:
        parent = ROOT / "runs/conjecture"
        parent.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="panels-qualification-", dir=parent))
    print(f"Panel qualification output is {out}", flush=True)
    host = sample_worker(out, "examples.qualify_panels")
    local = {**host, **read_json(out / "workload.json")}
    local["python"] = sys.version
    local["packages"] = {k: version(k) for k in ("torch", "numpy", "scipy", "sympy")}
    local["registration"] = read_json(out / "study/report/outcome.json")["registration"]
    revision = (
        subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=False
        )
        if shutil.which("git")
        else None
    )
    local["study_revision"] = (
        revision.stdout.strip() if revision and revision.returncode == 0 else None
    )
    write_json(out / "resources.json", local)
    compare(out, local)


if __name__ == "__main__":
    main()
