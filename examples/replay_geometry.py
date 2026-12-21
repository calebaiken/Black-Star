"""Replay a sealed study in one CPU process, optionally exercising checkpoint restarts."""

import argparse
import time
from pathlib import Path

import torch

from blackstar.generalization.manifest import file_sha
from blackstar.generalization.partition import sha
from blackstar.geometry.lock import sealed
from blackstar.geometry.records import RECORDS, publish, read
from blackstar.geometry.tasks import memory_check, schedule
from blackstar.geometry.train import run_fit
from blackstar.training import load


def replay(destination: Path, stage: str, exercise: bool = False, resume: bool = False):
    """Same registered tasks, different process lifetime. No test descriptor access."""
    if stage not in ("pilot", "confirm"):
        raise ValueError("replay is restricted to full grids")
    settings = schedule(stage)
    begin = time.perf_counter()
    if resume:
        if (
            (destination / "finished.json").exists()
            or read(destination / "plan.json") != settings
            or read(destination / "options.json") != {"exercise": exercise}
        ):
            raise ValueError("incompatible replay")
    else:
        destination.mkdir(parents=True, exist_ok=False)
        publish(destination / "plan.json", settings)
        publish(destination / "options.json", {"exercise": exercise})
    skipped = []
    first = min(seed for _, seed in settings["cells"])
    for name, seed in settings["cells"]:
        path = destination / f"{name}-{seed}"
        if resume and (path / "fit.json").exists():
            history = read(path / "fit.json")
            for key, entry in history["checkpoints"].items():
                if file_sha(path / f"{key}.pt") != entry["file_sha256"]:
                    raise ValueError("completed checkpoint changed")
            skipped.append(path.name)
            continue
        if exercise and seed == first and not path.exists():
            run_fit(path, stage, name, seed, stop_at=173)
        run_fit(path, stage, name, seed, resume=path.exists())
    publish(
        destination / "finished.json",
        {
            "fits": len(settings["cells"]),
            "skipped": skipped,
            "elapsed_this_invocation": time.perf_counter() - begin,
            "peak_process_bytes": memory_check(),
        },
    )


def identical(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(identical(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(identical(i, j) for i, j in zip(a, b, strict=True))
    return a == b


def restart(path):
    state = load(path / "last.pt")
    for timing in ("update_ns", "seconds", "tokens_per_second"):
        del state["log"][timing]
    return state


def compare(original: Path, repeat: Path, stage: str):
    """Recheck all files against their own locks before comparing semantic contents."""
    torch.set_num_threads(1)
    first = RECORDS / stage
    second = repeat / f"lock-{stage}"
    a, old = sealed(first, original / stage)
    b, new = sealed(second, repeat / stage)
    if a != stage or b != stage or old.keys() != new.keys():
        raise ValueError("different grids")
    mismatches = {
        k: [] for k in ("metadata", "curve", "audit", "best_step", "weights", "file", "restart")
    }
    restarted = []
    count = 0
    for key, fit in old.items():
        candidate = new[key]
        if candidate["resumed"]:
            restarted.append(key)
        for item in ("meta", "curve", "audit", "best_step"):
            if fit[item] != candidate[item]:
                mismatches["metadata" if item == "meta" else item].append(key)
        if not identical(restart(original / stage / key), restart(repeat / stage / key)):
            mismatches["restart"].append(key)
        if fit["checkpoints"].keys() != candidate["checkpoints"].keys():
            raise ValueError("checkpoint sets differ")
        for tag, record in fit["checkpoints"].items():
            count += 1
            current = candidate["checkpoints"][tag]
            if (record["step"], record["weights_sha256"]) != (
                current["step"],
                current["weights_sha256"],
            ):
                mismatches["weights"].append(f"{key}/{tag}")
            if record["file_sha256"] != current["file_sha256"]:
                mismatches["file"].append(f"{key}/{tag}")
    expected = read(first / "evaluation" / "analysis.json")["manifest"]
    observed = read(repeat / f"score-{stage}" / "summary.json")
    if (
        observed["lock_sha256"] != sha(read(second / "lock.json"))
        or observed["test_sha256"] != expected["test_sha256"]
    ):
        raise ValueError("repeat score provenance mismatch")
    scores = {}
    for system, item in expected["systems"].items():
        info = observed["systems"][system]
        data = read(repeat / f"score-{stage}" / f"{system}.json.gz")
        if (
            sha(data["scores"]) != info["sha256"]
            or file_sha(repeat / f"score-{stage}" / f"{system}.pt")
            != info["trajectory_file_sha256"]
        ):
            raise ValueError("repeat scores changed")
        scores[system] = {
            "scores_and_trajectory_digests": item["sha256"] == info["sha256"],
            "path_archive_bytes": item["trajectory_file_sha256"]
            == info["trajectory_file_sha256"],
        }
    byte_diff = mismatches.pop("file")
    return {
        "stage": stage,
        "first_lock_sha256": sha(read(first / "lock.json")),
        "repeat_lock": read(second / "lock.json"),
        "restarted_cells": restarted,
        "fits": len(old),
        "checkpoints": count,
        "file_mismatches": {
            tag: sum(row.endswith("/" + tag) for row in byte_diff)
            for tag in sorted({c.rsplit("/", 1)[1] for c in byte_diff})
        },
        "semantic_mismatches": mismatches,
        "systems": scores,
        "maximum_review_process_bytes": memory_check(),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("stage", choices=("pilot", "confirm"))
    p.add_argument("--exercise-resume", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--compare", type=Path, help="root of trusted original runs")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.compare is None:
        if a.output is not None:
            p.error("only comparison takes an output filename")
        replay(a.root / a.stage, a.stage, a.exercise_resume, a.resume)
    else:
        if a.output is None or a.resume or a.exercise_resume:
            p.error("comparison needs --output and no resume flags")
        check = compare(a.compare, a.root, a.stage)
        publish(a.output, check)
        print(check["fits"], "fits", check["checkpoints"], "checkpoints")
        if any(check["semantic_mismatches"].values()) or not all(
            s["scores_and_trajectory_digests"] for s in check["systems"].values()
        ):
            raise ArithmeticError("non-timing differences recorded")


if __name__ == "__main__":
    main()
