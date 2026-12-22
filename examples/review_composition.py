"""Recount paired endpoints and bootstrap intervals independently of the training package.

Run from the checkout. Only JSON, numeric arrays, UTF-8 tables and file checksums enter
this audit. With --archive include deep regrading without deserializing PyTorch files.
"""

import argparse
import csv
import hashlib
import math
from pathlib import Path

import numpy as np

from .repeat_composition import RESULTS, digest, load, read, require


def identical(left, right, what):
    if left != right:
        raise ValueError(f"mismatch in {what}")


def close(a, b, what="reported values", *, tol=2e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"invalid {what}")
    if not np.allclose(a, b, rtol=tol, atol=tol):
        raise ValueError(f"mismatch in {what}, max gap {abs(a - b).max()}")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def recount(question, report, seeds, plan, arms, strata=None):
    """Use integer multiplicities until the final normalization, including crossed levels."""
    u, v = [np.asarray(arms[name], dtype=float) for name in (report["first"], report["second"])]
    difference = u - v
    identical(list(difference.shape), report["shape"], "group shape")
    identical(len(u), len(seeds), "seed count")
    close([u.mean(), v.mean()], [report["first_mean"], report["second_mean"]], question)
    totals = difference.reshape(len(seeds), -1).sum(axis=1)
    means = totals / (difference.size // len(seeds))
    close(means, [report["seed_differences"][str(i)] for i in seeds], question)
    close([means.mean(), means.std(ddof=1)], [report["mean"], report["sd"]], question)
    higher = report["direction"] == "higher"
    identical(
        report["supported"], bool(means.mean() > 0 if higher else means.mean() < 0), question
    )
    rng = np.random.default_rng(plan["seed"])

    def mult(n):
        return rng.multinomial(n, [1 / n] * n, size=plan["draws"])

    # First sum across sampled seeds. Use the same drawn groups for every sampled seed.
    pooled = np.tensordot(mult(len(seeds)), difference, axes=1)
    if difference.ndim == 3:
        a, n = mult(difference.shape[1]), mult(difference.shape[2])
        values = ((pooled * n[:, None, :]).sum(2) * a).sum(1)
    else:
        identical(len(strata), difference.shape[1], question)
        counts = np.empty_like(pooled)
        for key in dict.fromkeys(strata):
            mask = [s == key for s in strata]
            counts[:, mask] = mult(sum(mask))
        values = (pooled * counts).sum(axis=1)
    ci = np.percentile(values / difference.size, [2.5, 97.5])
    close(ci, report["interval"], f"{question} interval")


def mechanical_arms(report, test, samples, seeds):
    split = report["population"]
    system = report["first"].partition("_")[0]
    if system in ("force", "rollout"):
        system = "duffing"
    section = test[system][split]["inputs"]
    if system == "graph":
        groups = [(len(t["mass"]), t["topology"], t["alpha2"]) for t in section]
        views = 1
    else:
        groups = [t["k"] for t in section]
        views = 4
    arms = {}
    for name in (report["first"], report["second"]):
        arm = []
        for seed in seeds:
            (case,) = (
                item
                for key, item in samples.items()
                if key.startswith(f"{name}-{seed}/") and report["budget"] in item["roles"]
            )
            x = case["panels"][split]["metrics"][report["endpoint"]]
            arm.append([math.fsum(x[j : j + views]) / views for j in range(0, len(x), views)])
        arms[name] = arm
    return arms, groups


def algebra_checks(root, analysis, test, plan, seeds):
    arms = read(root / "primary.json.gz")
    rows = read(root / "readers.json.gz")
    outcomes = read(root / "outcomes.json.gz")
    identical(sum(r["n"] for r in rows), analysis["derivative_outputs"], "derivative total")
    identical(len(read(root / "scope.json.gz")), analysis["off_task_outputs"], "scope total")
    for row, (seed, snapshot, method, split, view, bins) in zip(rows, outcomes, strict=True):
        identical(
            [row[k] for k in ("seed", "snapshot", "method", "split", "view")],
            [seed, snapshot, method, split, view],
            "scoring indices",
        )
        identical(len(test["algebra"][split]), sum(bins.values()), "attempted cases")
        close(row["equivalent"] * row["n"], bins.get("equivalent", 0), "accepted cases")
    arithmetic = table(root / "arithmetic.csv")
    identical(sum(int(r["n"]) for r in arithmetic), analysis["primitive_outputs"], "unit total")
    for q, summary in analysis["primary"].items():
        split = summary["population"]
        strata = None if split == "scale" else [r["family"] for r in test["algebra"][split]]
        recount(q, summary, seeds, plan, arms[q], strata)
        for k, grid in arms[q].items():
            actual = np.array(grid).reshape(len(seeds), -1).mean(1)
            if split == "scale":
                data = {
                    int(r["seed"]): float(r["mae"])
                    for r in arithmetic
                    if r["method"] == k and r["split"] == split
                }
            else:
                data = {
                    r["seed"]: r[summary["endpoint"]]
                    for r in rows
                    if r["method"] == k
                    and r["split"] == split
                    and r["view"] == "anchor"
                    and r["snapshot"] == "last"
                }
            close(actual, [data[i] for i in seeds], q)


def physics_checks(root, analysis, test, plan, seeds):
    samples = read(root / "trajectories.json.gz")
    for reports in (analysis["primary"], analysis["sensitivity"]):
        for q, summary in reports.items():
            arms, strata = mechanical_arms(summary, test, samples, seeds)
            recount(q, summary, seeds, plan, arms, strata)
    groups = calls = 0
    for info in samples.values():
        for panel in info["panels"].values():
            if "metrics" not in panel:
                continue
            metrics = panel["metrics"]
            n = len(metrics["state_rmse"])
            if not n or {len(v) for v in metrics.values()} != {n}:
                raise ValueError("missing trajectory")
            groups += n
            calls += panel["evaluations"]
            if "angular_mse" in metrics:
                close(
                    np.square(metrics["state_rmse"]),
                    np.add(metrics["radial_mse"], metrics["angular_mse"]),
                    "polar error identity",
                )
            if "ambiguity_bound" in metrics:
                require(
                    np.all(
                        np.subtract(metrics["two_law_mean_rmse"], metrics["ambiguity_bound"])
                        >= -1e-12
                    ),
                    "triangle inequality violated",
                )
    identical(groups, analysis["trajectories_excluding_aliases"], "trajectories")
    identical(calls, analysis["rollout_evaluations"], "evaluations")


def file_digest(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def archive_jobs(base, stage, root, lock, fits, labels):
    training, predictions = base / stage, base / f"predictions-{stage}"
    identical(digest(read(training / "plan.json")["schedule"]), lock["run_sha256"], "schedule")
    complete = read(training / "complete.json")
    for fit in fits:
        key = f"{fit['name']}-{fit['seed']}"
        directory = training / key
        identical(read(directory / "fit.json"), fit, key)
        identical(file_digest(directory / "fit.json"), complete["fits"][key], key)
        for file, item in fit["checkpoints"].items():
            identical(file_digest(directory / f"{file}.pt"), item["file_sha256"], key)
    plan = read(predictions / "plan.json")
    manifest = read(predictions / "complete.json")
    identical(manifest, read(root / "inference.json"), "inference manifest")
    identical(set(manifest), set(plan["jobs"]), "job count")
    identical(plan["lock_sha256"], digest(lock), "lock")
    identical(plan["test_sha256"], digest(labels), "test")
    sha = digest(plan)
    for job in plan["jobs"]:
        row = manifest[job]
        path = predictions / f"{job}.json.gz"
        identical(file_digest(path), row["file_sha256"], job)
        payload = read(path)
        identical({**payload["record"], "file_sha256": row["file_sha256"]}, row, job)
        identical(row["plan_sha256"], sha, job)
        identical(row["job"], job, job)
        identical(digest(payload["outputs"]), row["outputs_sha256"], job)
        yield job, payload["outputs"]


def verify(study, stage, archive=None):
    base = RESULTS / study
    root = base / stage / "evaluation"
    config = read(Path("configs") / f"composition_{study}.json")
    plan = read(base / "design/index.json")
    identical(digest(config), plan["config_sha256"], "plan")
    for role in ("banks", "development", "test"):
        key = f"{stage}_{role}"
        data = read(base / "design" / f"{key}.json.gz")
        identical(digest(data), plan["records"][key], key)
    lock, fits, analysis = load(base / stage)
    seeds = config["stages"][stage]["seeds"]
    identical(seeds, analysis["seeds"], "registered seeds")
    identical(digest(data), analysis["test_sha256"], "test labels")
    identical(len(fits), lock["fits"], "fits")
    methods = sorted({f["name"] for f in fits})
    identical(
        sorted((f["seed"], f["name"]) for f in fits),
        [(i, m) for i in sorted(seeds) for m in methods],
        "full paired grid",
    )
    identical(sum(f["settings"]["steps"] for f in fits), lock["updates"], "optimizer steps")
    identical(sum(len(f["checkpoints"]) for f in fits), lock["checkpoints"], "checkpoints")
    for f in fits:
        identical(f["run_sha256"], lock["run_sha256"], "fit run")
        identical(
            f["presentations"], f["settings"]["batch"] * f["settings"]["steps"], "exposure"
        )
    checks = {"algebra": algebra_checks, "physics": physics_checks}
    checks[study](root, analysis, data, config["bootstrap"], seeds)
    print(
        f"{study} {stage} · {len(fits)} fits, {lock['updates']} updates, "
        f"{lock['checkpoints']} checkpoint hashes, {len(analysis['primary'])} contrasts"
    )
    if archive:
        jobs = archive_jobs(archive / study, stage, root, lock, fits, data)
        if study == "algebra":
            from .regrade_algebra import regrade
        else:
            from .regrade_physics import regrade
        print(regrade(data, jobs, root, analysis, config))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="also check original untracked run files")
    parser.add_argument("--study", choices=("algebra", "physics"))
    parser.add_argument("--stage", choices=("pilot", "confirm"))
    args = parser.parse_args()
    for study in [args.study] if args.study else ["algebra", "physics"]:
        for stage in [args.stage] if args.stage else ["pilot", "confirm"]:
            verify(study, stage, args.archive)


if __name__ == "__main__":
    main()
