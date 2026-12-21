"""Paired, crossed seed and physical-group analysis of the frozen geometry endpoints."""

import argparse
import csv
import io
from pathlib import Path

import numpy as np

from ..generalization.partition import sha
from .lock import sealed
from .records import configuration, locked, publish, publish_bytes, read, require_hash
from .tasks import conditions

PRIMARY = {
    "G1": ("graph", "potential", "message", "state_nrmse"),
    "G2": ("graph", "equivariant", "message", "state_nrmse"),
    "G3": ("graph", "potential", "equivariant", "momentum_drift"),
    "P1": ("harmonic", "phase", "data", "circular_mse"),
    "P2": ("harmonic", "symplectic_phase", "symplectic", "circular_mse"),
    "P3": ("harmonic", "action_phase", "phase", "true_energy_drift"),
}


def _counts(indices, n):
    values = np.zeros((len(indices), n), dtype=np.int16)
    np.add.at(values, (np.arange(len(indices))[:, None], indices), 1)
    return values


def weights(seeds, strata, draws, seed):
    """One seed draw × one stratified group draw. Never resample views or time steps."""
    if seeds < 1 or not strata or draws < 1:
        raise ValueError("empty resampling population")
    rng = np.random.default_rng(seed)
    left = _counts(rng.integers(seeds, size=(draws, seeds)), seeds)
    right = np.zeros((draws, len(strata)), dtype=np.int16)
    for value in sorted(set(strata)):
        select = np.array(strata) == value
        n = int(select.sum())
        right[:, select] = _counts(rng.integers(n, size=(draws, n)), n)
    return (left[:, :, None] * right[:, None, :]).reshape(draws, -1) / (seeds * len(strata))


def group_values(rows, info):
    """Keep an unresolved group missing if any of its views is missing."""
    raw = np.asarray(rows, dtype=np.float64)
    views = info["views"]
    if raw.ndim != 2 or raw.shape[1] != views * len(info["strata"]) or np.isinf(raw).any():
        raise ValueError("wrong number of views or invalid metric")
    return raw.reshape(len(raw), -1, views).mean(-1)


def summarize(matrix, draw_matrix):
    """Missing secondaries have a descriptive mean over fully resolved groups only."""
    complete = np.isfinite(matrix)
    valid = complete.sum(axis=1)
    values = [
        float(x[np.isfinite(x)].mean()) if n else None
        for x, n in zip(matrix, valid, strict=True)
    ]
    all_seeds = all(v is not None for v in values)
    enough = all_seeds and len(values) > 1
    bounds = None
    if enough and complete.all():
        replicates = draw_matrix @ matrix.ravel()
        bounds = np.quantile(replicates, [0.025, 0.975]).tolist()
    return {
        "values": values,
        "mean": float(np.mean(values)) if all_seeds else None,
        "sd": float(np.std(values, ddof=1)) if enough else None,
        "interval": bounds,
        "groups_per_seed": matrix.shape[1],
        "resolved": valid.tolist(),
    }


def matrix_set(condition, info):
    keys = condition[0].keys()
    if not all(c.keys() == keys for c in condition):
        raise ValueError("different metric schemas between seeds")
    return {key: group_values([c[key] for c in condition], info) for key in keys}


def contrasts(system, arms):
    pairs = {(arm, "message" if system == "graph" else "data") for arm in arms}
    pairs.update((left, right) for s, left, right, _ in PRIMARY.values() if s == system)
    if system == "graph":
        pairs.update(
            {("potential", "pairwise"), ("equivariant", "pairwise"), ("augmented", "mlp")}
        )
    for a, b in (("symplectic_phase", "symplectic"), ("action_phase", "action")):
        if a in arms:
            pairs.add((a, b))
    return sorted((a, b) for a, b in pairs if a != b)


def compare(system, observations, draw_matrix):
    output = {}
    for first, second in contrasts(system, observations):
        a, b = observations[first], observations[second]
        output[f"{first}-{second}"] = {
            key: summarize(a[key] - b[key], draw_matrix) for key in a.keys() & b.keys()
        }
    return output


def to_csv(path, rows):
    headers = list(dict.fromkeys(k for row in rows for k in row))
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=headers, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    publish_bytes(path, stream.getvalue().encode())


def summary_row(label, result, seeds):
    bounds = result["interval"] or (None, None)
    return {
        **label,
        "mean": result["mean"],
        "sd": result["sd"],
        "lower": bounds[0],
        "upper": bounds[1],
        "resolved_groups": sum(result["resolved"]),
        "total_groups": result["groups_per_seed"] * len(result["values"]),
        **{f"seed_{seed}": value for seed, value in zip(seeds, result["values"], strict=True)},
    }


def tables(system, study, plan, stage, training, output):
    analysis = plan["analysis"]
    seeds = plan["study"][stage]["seeds"]
    arms = conditions(plan)[system]
    methods = study["models"]
    if set(methods) != set(arms) or any(
        set(m) != set(map(str, seeds)) for m in methods.values()
    ):
        raise ValueError("missing models or replicate")
    result = {}
    for split, info in study["groups"].items():
        w = weights(len(seeds), info["strata"], analysis["draws"], analysis["bootstrap_seed"])
        panel = {}
        for name, values in study["controls"][split].items():
            controls = matrix_set([values], info)
            for metric, arr in controls.items():
                output["controls"].append(
                    summary_row(
                        {"system": system, "split": split, "method": name, "metric": metric},
                        summarize(arr, None),
                        ["control"],
                    )
                )
        tags = ["last"]
        if split == "ood":
            tags = list(training[f"{system}_{arms[0]}-{seeds[0]}"]["meta"]["task"]["snapshots"])
        for tag in tags:
            measures = {}
            label = {"system": system, "split": split, "snapshot": tag}
            for method in arms:
                rows = [methods[method][str(s)][tag][split] for s in seeds]
                measures[method] = matrix_set(rows, info)
                for i, seed in enumerate(seeds):
                    cell = training[f"{system}_{method}-{seed}"]
                    k = cell["meta"]["task"]["snapshots"][tag]
                    cpu = cell["snapshot_cpu_s"][tag]
                    fields = {
                        "seed": seed,
                        "step": k,
                        "examples": k * plan["training"]["batch"],
                        "cpu_s": cpu,
                        "parameters": cell["meta"]["parameters"],
                    }
                    for m, arr in measures[method].items():
                        finite = arr[i, np.isfinite(arr[i])]
                        fields[m] = float(finite.mean()) if len(finite) else None
                    output["per_seed"].append({**label, "method": method, **fields})
                for m, arr in measures[method].items():
                    output["estimates"].append(
                        summary_row(
                            {**label, "method": method, "metric": m}, summarize(arr, w), seeds
                        )
                    )
            changes = compare(system, measures, w)
            for pair, metrics in changes.items():
                for m, r in sorted(metrics.items()):
                    output["contrasts"].append(
                        summary_row({**label, "contrast": pair, "metric": m}, r, seeds)
                    )
            panel[tag] = changes
        result[split] = panel
    return result


def symmetry_table(study, plan, stage, output):
    seeds = plan["study"][stage]["seeds"]
    strata = study["symmetry_sizes"]
    w = weights(
        len(seeds), strata, plan["analysis"]["draws"], plan["analysis"]["bootstrap_seed"]
    )
    info = {"views": 1, "strata": strata}
    maxima = {}
    for method, by_seed in study["symmetry"].items():
        for action in study["symmetry_reference"]:
            rows = [by_seed[str(seed)][action] for seed in seeds]
            for field, x in matrix_set(rows, info).items():
                label = {
                    "method": method,
                    "action": action,
                    "metric": field,
                    "max": float(x.max()),
                }
                output["symmetry"].append(summary_row(label, summarize(x, w), seeds))
                if field.endswith("normalized") and (
                    method in ("potential", "pairwise", "equivariant")
                    or method == "message"
                    and action == "permutation"
                ):
                    maxima[method] = max(maxima.get(method, 0.0), float(x.max()))
    return maxima


def analyze(source: Path, lock: Path, destination: Path):
    """Publish small human-readable CSV tables, plus raw group-level scores and fingerprints."""
    if destination.exists():
        raise FileExistsError(destination)
    plan = configuration()
    stage, training = sealed(lock)
    record = read(source / "summary.json")
    if (
        record["lock_sha256"] != sha(read(lock / "lock.json"))
        or record["stage"] != stage
        or record["config_sha256"] != sha(plan)
        or record["test_sha256"] != sha(locked(f"{stage}_test"))
    ):
        raise ValueError("scores and fit lock mismatch")
    output = {key: [] for key in ("per_seed", "controls", "contrasts", "estimates", "symmetry")}
    scores = {}
    primary = {}
    references = {}
    maxima = {}
    for system in conditions(plan):
        item = read(source / f"{system}.json.gz")
        study = item["scores"]
        require_hash(study, record["systems"][system]["sha256"], system)
        scores[system] = study
        references[system] = study["checks"]
        if system == "graph":
            maxima["equivariance"] = symmetry_table(study, plan, stage, output)
        for arm, records in study["models"].items():
            for metric, applies in [
                (
                    "symplectic_defect",
                    arm
                    in (
                        "potential",
                        "pairwise",
                        "symplectic",
                        "symplectic_phase",
                        "action",
                        "action_phase",
                    ),
                ),
                (
                    "reversibility_rmse",
                    system == "graph"
                    or arm in ("symplectic", "symplectic_phase", "action", "action_phase"),
                ),
            ]:
                if system not in ("damped", "driven") and applies:
                    maxima.setdefault(metric, {})[f"{system}_{arm}"] = max(
                        max(case[metric])
                        for seed in records.values()
                        for case in seed["last"].values()
                    )
        changes = tables(system, study, plan, stage, training, output)
        for claim, (s, a, b, field) in PRIMARY.items():
            if system != s:
                continue
            primary[claim] = {"system": s, "contrast": f"{a}-{b}", "metric": field, "ood": {}}
            for tag, pairs in changes["ood"].items():
                primary[claim]["ood"][tag] = pairs[f"{a}-{b}"][field]
            last = primary[claim]["ood"]["last"]
            primary[claim]["negative_mean_all_resolved"] = bool(
                last["mean"] is not None
                and last["mean"] < 0
                and min(last["resolved"]) == last["groups_per_seed"]
            )
    for key, rows in output.items():
        to_csv(destination / f"{key}.csv", rows)
    publish(destination / "trajectories.json.gz", scores)
    publish(destination / "reference.json", references)
    report = {
        "manifest": record,
        "primary": primary,
        "guaranteed_maxima": maxima,
        "scores_sha256": sha(scores),
        "rows": {k: len(v) for k, v in output.items()},
    }
    publish(destination / "analysis.json", report)
    print(stage, report["rows"])
    for claim, estimate in sorted(primary.items()):
        print(claim, estimate["ood"]["last"]["mean"], estimate["ood"]["last"]["interval"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("lock", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    analyze(a.source, a.lock, a.destination)
