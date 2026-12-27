import csv
import ctypes
import shutil
import subprocess

import pytest

from examples import qualify_conjecture as qualification


def test_win32_physical_memory_uses_64_bit_byte_counters(monkeypatch):
    def query(pointer):
        status = ctypes.cast(pointer, ctypes.POINTER(qualification.MemoryStatus)).contents
        assert status.length == 64
        status.total = 8 * 2**30
        status.available = 5 * 2**30
        return True

    assert qualification.MemoryStatus.available.offset == 16
    monkeypatch.setattr(qualification, "windows_memory_query", lambda: query)
    monkeypatch.setattr(qualification.sys, "platform", "win32")
    assert qualification.physical_memory() == (8 * 2**30, 5 * 2**30)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_sampling_keeps_baseline_peak_and_failed_runs_distinct(
    tmp_path, monkeypatch, exit_code
):
    mib = qualification.MIB
    free = iter([3 * mib, mib, 2 * mib])
    monkeypatch.setattr(qualification, "physical_memory", lambda: (8 * mib, next(free)))

    class Worker:
        samples = 0

        def __init__(self, command, *, cwd, env):
            assert command[-2:] == ["--worker", str(tmp_path)]
            assert env["OMP_NUM_THREADS"] == env["OPENBLAS_NUM_THREADS"] == "1"

        def wait(self, timeout):
            self.samples += 1
            if self.samples == 1:
                raise subprocess.TimeoutExpired("worker", timeout)
            return exit_code

        def poll(self):
            return exit_code

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    # Patch Popen only while the monitor runs, leaving platform introspection independent.
    monkeypatch.setattr(qualification.platform, "processor", lambda: "fixture")
    monkeypatch.setattr(qualification.platform, "platform", lambda: "fixture")
    monkeypatch.setattr(qualification.subprocess, "Popen", Worker)
    if exit_code:
        with pytest.raises(subprocess.CalledProcessError, match="7"):
            qualification.measure(tmp_path)
        assert not (tmp_path / "resources.json").exists()
    else:
        study = tmp_path / "study"
        study.mkdir()
        qualification.write_json(tmp_path / "affinity.json", {"logical_cpu": 1})
        qualification.write_json(
            study / "outcome.json",
            {"rows": 3072, "elapsed_s": 3.5, "process_cpu_s": 2.0, "peak_process_mib": 0.5},
        )
        qualification.write_json(
            study / "manifest.json",
            {k: "fixture" for k in ("revision", "python", "torch", "numpy", "split_digest")},
        )
        metrics = qualification.measure(tmp_path)
        assert metrics["system_total_mib"] == 8
        assert metrics["system_baseline_used_mib"] == 5
        assert metrics["system_peak_used_mib"] == 7
        assert metrics["system_peak_above_baseline_mib"] == 2
        assert metrics["system_end_used_mib"] == 6
        assert metrics["system_min_available_mib"] == 1
        assert metrics["process_cpu_s"] == 2.0 and metrics["elapsed_s"] == 3.5
        assert metrics["peak_process_mib"] == 0.5
        assert metrics["sample_count"] == 3
    with (tmp_path / "system-memory.csv").open(newline="") as f:
        assert [r["phase"] for r in csv.DictReader(f)] == ["before", "running", "after"]


def test_comparison_uses_wheel_replay_and_preserves_absent_counters(tmp_path):
    first = qualification.FIRST
    shutil.copytree(first, tmp_path / "receipt")
    historical = qualification.read_json(first / "wheel_replay.json")
    manifest = qualification.read_json(first / "manifest.json")
    local = {
        **{k: 0.5 for k in qualification.METRICS},
        "platform": "fixture",
        "split_digest": manifest["split_digest"],
        "rows": 3072,
    }
    instrumented = {**local, "study_revision": "fixture", "process_cpu_s": 0.25}
    qualification.compare(tmp_path, local, instrumented)
    report = qualification.read_json(tmp_path / "comparison.json")
    for key, match in report["replay"].items():
        assert match["sha256"] == historical[key]["first_sha256"]
        assert match["exact_match"] == (
            historical[key]["first_sha256"] == historical[key]["repeat_sha256"]
        )
    metrics = report["metrics"]
    assert metrics["elapsed_s"]["linux_wheel"] == historical["repeat_seconds"]
    assert metrics["elapsed_s"]["delta_from_linux_wheel"] == 0.5 - historical["repeat_seconds"]
    assert metrics["peak_process_mib"]["linux_wheel"] == historical["repeat_peak_mib"]
    assert metrics["process_cpu_s"]["linux_wheel"] is None
    assert metrics["system_peak_used_mib"]["linux_wheel"] is None
    assert metrics["process_cpu_s"]["delta_from_instrumented"] == 0.25
    assert report["local_criteria"] == report["linux_criteria"]


def test_instrumented_linux_summary_matches_memory_trace():
    path = qualification.LINUX_RESOURCES
    reference = qualification.read_json(path)
    with (path.parent / reference["samples_file"]).open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == reference["sample_count"]
    assert rows[0]["phase"] == "before" and rows[-1]["phase"] == "after"
    assert all(row["phase"] == "running" for row in rows[1:-1])
    used = [int(r["total_physical_bytes"]) - int(r["available_physical_bytes"]) for r in rows]
    assert used == [int(r["used_physical_bytes"]) for r in rows]
    assert max(used) / qualification.MIB == reference["system_peak_used_mib"]
    assert (max(used) - used[0]) / qualification.MIB == reference[
        "system_peak_above_baseline_mib"
    ]


def test_panel_signatures_separate_clock_outcomes_and_count_receipts(tmp_path):
    from blackstar.geometry.records import publish
    from examples.qualify_panels import signatures

    trials = tmp_path / "trials"

    def row(cap, state, elapsed):
        return {
            "id": "case",
            "pool_scored": 1,
            "cap": cap,
            "events": [[[1], 0.2, state, True, True, True, True, False, elapsed]],
        }

    rows = [row(1, "verified", 0.01), row(None, "refuted", 0.01)]
    publish(trials / "first.json.gz", rows)
    publish(trials / "timing.json.gz", [row(1, "verified", 0.02), row(None, "refuted", 0.02)])
    publish(trials / "late.json.gz", [row(1, "verified", 0.01), row(None, "verified", 0.01)])
    keys = signatures(tmp_path)
    assert keys["first.json.gz"] == keys["timing.json.gz"]
    assert keys["first.json.gz"]["count"] == keys["late.json.gz"]["count"]
    assert keys["first.json.gz"]["clock"] != keys["late.json.gz"]["clock"]
