"""Read-only, standard-library recount of the geometry study. No checkpoints required."""

import argparse
import csv
import gzip
import hashlib
import itertools
import json
import math
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path("results/geometry")
CLAIMS = {
    "G1": ("graph", "potential", "message", "state_nrmse"),
    "G2": ("graph", "equivariant", "message", "state_nrmse"),
    "G3": ("graph", "potential", "equivariant", "momentum_drift"),
    "P1": ("harmonic", "phase", "data", "circular_mse"),
    "P2": ("harmonic", "symplectic_phase", "symplectic", "circular_mse"),
    "P3": ("harmonic", "action_phase", "phase", "true_energy_drift"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(path):
    with (
        gzip.open(path, "rt", encoding="utf8")
        if path.suffix == ".gz"
        else path.open(encoding="utf8")
    ) as f:
        return json.load(f)


def digest(value):
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def close(a, b):
    require(math.isclose(a, b, abs_tol=1e-13, rel_tol=1e-11), f"recount mismatch {a}, {b}")


def design(root=ROOT):
    index = load(root / "design/index.json")
    plan = load(Path("configs/geometry.json"))
    require(index["config_sha256"] == digest(plan), "plan changed")
    radii = set()
    shapes = set()
    for key, checksum in index["records"].items():
        content = load(root / "design" / f"{key}.json.gz")
        require(digest(content) == checksum, key)
        if key.endswith("banks"):
            continue
        for split in content.values():
            for state in split["graph"]:
                key2 = tuple(
                    sorted(
                        sum((a - b) ** 2 for a, b in zip(x, y, strict=True))
                        for x, y in itertools.combinations(state["q"], 2)
                    )
                )
                require(key2 not in shapes, "congruent configurations across physical groups")
                shapes.add(key2)
            for state in split["oscillator"]:
                amplitude = state["radius"]
                require(amplitude not in radii, "repeated amplitude")
                radii.add(amplitude)
    require(
        {"oscillator": len(radii), "graph": len(shapes)}
        == index["orbit_audit"]["distinct_orbits"],
        "orbit audit mismatch",
    )
    return plan, len(shapes), len(radii)


def training_audit(stage, plan, directory, archive=None):
    root = directory / stage
    training = load(root / "training.json.gz")
    lock = load(root / "lock.json")
    seeds = plan["study"][stage]["seeds"]
    require(lock["training_sha256"] == digest(training), "fit commitment")
    require(len(training) == lock["fits"] == len(seeds) * 35, "incomplete fit grid")
    banks = load(directory / "design" / f"{stage}_banks.json.gz")
    expected = {}
    for i, bank in banks.items():
        for track in ("graph", "oscillator"):
            seen = Counter(str(v) for row in bank for v in row[track])
            require(
                len(bank) == 300 and len(seen) == 480 and set(seen.values()) == {10},
                "exposures",
            )
            expected[int(i), track] = (
                digest(bank),
                digest([digest(r) for r in bank]),
                digest(seen),
            )
    files = 0
    for key, cell in training.items():
        meta = cell["meta"]["task"]
        track = "graph" if key.startswith("graph_") else "oscillator"
        require(key == f"{meta['name']}-{meta['seed']}" and meta["stage"] == stage, "wrong key")
        measured = cell["audit"]
        require(
            (meta["bank_sha256"], measured["order_sha256"], measured["exposure_sha256"])
            == expected[meta["seed"], track],
            "bank mismatch",
        )
        require(
            cell["step"] == 300
            and measured["presentations"] == 4800
            and measured["supervised_coordinates"] == 38400,
            "budget mismatch",
        )
        require(
            cell["peak_process_bytes"] < 3 * 1024**3
            and 500 <= cell["meta"]["parameters"] <= 10000,
            "unsupported worker or model size",
        )
        require(measured["lr_sha256"] == digest([0.004] * 300), "learning rate changed")
        for label, entry in cell["checkpoints"].items():
            if archive is not None:
                path = archive / stage / key / f"{label}.pt"
                require(file_digest(path) == entry["file_sha256"], str(path))
            files += 1
    require(files == lock["checkpoints"], "checkpoint count")
    return training, lock


def budgets(root, plan):
    training = load(root / "pilot/training.json.gz")
    times = {}
    for fit in training.values():
        times.setdefault(fit["meta"]["task"]["name"], []).append(fit["update_cpu_s"])
    table = load(root / "pilot/budget.json")
    require(table["plan_sha256"] == digest(plan), "timing plan changed")
    for name, items in times.items():
        prefix = name.split("_")[0] + "_"
        cost = statistics.median(items)
        target = min(statistics.median(t) for key, t in times.items() if key.startswith(prefix))
        count = max(1, round(300 * target / cost))
        require(table["steps"][name] == count, "CPU prefix mismatch")
    return table["steps"]


def differences(scores, seeds, claim, snapshot):
    """Recount the per-seed paired estimates by averaging complete physical groups."""
    system, a, b, metric = CLAIMS[claim]
    panel = scores[system]
    stride = 4 if system == "harmonic" else 1
    n = 24 if stride == 4 else 40
    diffs = []
    for seed in seeds:
        left, right = (
            panel["models"][arm][str(seed)][snapshot]["ood"][metric] for arm in (a, b)
        )
        require(len(left) == len(right) == stride * n, "incomplete test sample")
        row = []
        for i in range(0, stride * n, stride):
            row.append(statistics.fmean(left[j] - right[j] for j in range(i, i + stride)))
        diffs.append(row)
    return diffs


def recount(stage, plan, root=ROOT, archive=None):
    training, lock = training_audit(stage, plan, root, archive)
    counts = budgets(root, plan)
    if stage == "confirm":
        for fit in training.values():
            task = fit["meta"]["task"]
            require(
                task["snapshots"]["compute"] == counts[task["name"]], "unmatched compute prefix"
            )
    folder = root / stage / "evaluation"
    scores = load(folder / "trajectories.json.gz")
    report = load(folder / "analysis.json")
    require(report["manifest"]["lock_sha256"] == digest(lock), "wrong lock")
    require(report["scores_sha256"] == digest(scores), "scores changed")
    for system, study in scores.items():
        info = report["manifest"]["systems"][system]
        require(info["sha256"] == digest(study), system)
        if archive is not None:
            path = archive / f"score-{stage}" / f"{system}.pt"
            require(file_digest(path) == info["trajectory_file_sha256"], "trajectory mismatch")
    seeds = plan["study"][stage]["seeds"]
    for name, rows in report["rows"].items():
        with (folder / f"{name}.csv").open(newline="", encoding="utf8") as f:
            require(sum(1 for _ in csv.DictReader(f)) == rows, "incomplete CSV")
    for claim, entry in sorted(report["primary"].items()):
        sys, a, b, metric = CLAIMS[claim]
        require(
            (entry["system"], entry["contrast"], entry["metric"]) == (sys, a + "-" + b, metric),
            "contrast",
        )
        for tag, summary in entry["ood"].items():
            groups = differences(scores, seeds, claim, tag)
            means = [statistics.fmean(row) for row in groups]
            for v, w in zip(means, summary["values"], strict=True):
                close(v, w)
            close(statistics.fmean(means), summary["mean"])
            close(statistics.stdev(means), summary["sd"])
        final = entry["ood"]["last"]
        require((final["mean"] < 0) == entry["negative_mean_all_resolved"], "wrong decision")
        print(f"{stage} {claim} {entry['contrast']} {metric} {final['mean']:+.9g}")
    require(set(report["primary"]) == set(CLAIMS), "claims missing")
    print(
        f"{stage} verified {len(training)} fits, {lock['updates']} updates and {lock['checkpoints']} checkpoint records"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("pilot", "confirm", "both"), default="both")
    p.add_argument("--archive", type=Path, help="optional extracted geometry checkpoint root")
    args = p.parse_args()
    cfg, n, m = design()
    print(f"Distinct groups: {n} particle shapes and {m} clock amplitudes")
    for stage in ("pilot", "confirm") if args.stage == "both" else (args.stage,):
        recount(stage, cfg, archive=args.archive)
