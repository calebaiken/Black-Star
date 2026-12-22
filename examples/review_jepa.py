"""Independently recount public study records and optionally inspect original raw outputs.

Uses NumPy and the standard library. Imports no Black Star model or study scorer.
Never deserializes checkpoints.
"""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from statistics import median

import numpy as np

from .composition_checks import close, identical, recount, table
from .regrade_jepa_trees import check as check_trees
from .regrade_physics import decode, drift, graph, states
from .repeat_composition import digest, load, read, require

ROOT = Path("results/jepa")
ARMS = ("base", "joint", "observable", "detached", "shuffled", "stop", "short")


def hash_file(path):
    with path.open("rb") as f:
        fingerprint = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            fingerprint.update(chunk)
        return fingerprint.hexdigest()


def verify_fit(plan, phase, records, banks, archive):
    seeds = plan["stages"][phase]["seeds"]
    arms = ARMS + (("light", "heavy") if phase == "pilot" else ())
    fits = {(row["name"], row["seed"]): row for row in records}
    require(
        len(fits) == len(records) == len(seeds) * len(arms) * len(plan["systems"]),
        "incomplete training grid",
    )
    for system, spec in plan["systems"].items():
        for seed in seeds:
            block = {arm: fits[f"{system}-{arm}", seed] for arm in arms}
            for key in (
                "order_sha256",
                "backbone_start",
                "exposure_sha256",
                "presentations",
                "labels",
                "rates_sha256",
            ):
                identical(len({r[key] for r in block.values()}), 1, key)
            for key in ("parameters", "predictor_start"):
                identical(len({r[key] for a, r in block.items() if a != "base"}), 1, key)
            identical(
                block["base"]["backbone_final"],
                block["detached"]["backbone_final"],
                "indirect gradient path",
            )
            bank = banks[str(seed)]
            batches = bank["order"]
            n = plan["stages"][phase]["train"]
            counts = Counter(str(i) for b in batches for i in b)
            steps = plan["training"]["steps"]
            require(len(counts) == n and len(batches) == steps, "wrong exposure size")
            for ids, order in zip(batches, bank["shuffle"], strict=True):
                views = spec.get("views", 4)
                require(
                    len(ids) == plan["training"]["batch"]
                    and sorted(order) == list(range(len(ids))),
                    "non-permutation",
                )
                require(
                    all(ids[i] // views != ids[j] // views for i, j in enumerate(order)),
                    "same orbit target",
                )
            for arm, row in block.items():
                identical(row["order_sha256"], digest(batches), "batch order")
                identical(row["exposure_sha256"], digest(counts), "exposures")
                identical(
                    row["rates_sha256"], digest([plan["training"]["lr"]] * steps), "rates"
                )
                identical(row["settings"]["seed"], seed, "seed")
                identical(row["presentations"], sum(counts.values()), "presentations")
                trace = row["objective_gradients"]
                identical(
                    [x["step"] for x in trace],
                    [1, *range(10, steps + 1, 10)],
                    "gradient sampling",
                )
                for value in trace:
                    weight = row["extra"]["options"]["weight"]
                    close(
                        value["auxiliary_norm"] * weight,
                        value["weighted_norm"],
                        "gradient weighting",
                    )
                    if arm in ("base", "detached"):
                        require(
                            value["cosine"] is None and value["auxiliary_norm"] == 0,
                            "auxiliary path into A or D",
                        )
                if archive:
                    for tag, saved in row["checkpoints"].items():
                        path = archive / phase / f"{row['name']}-{seed}" / f"{tag}.pt"
                        identical(hash_file(path), saved["file_sha256"], str(path))


def recount_metrics(plan, phase, inputs, reference, report, entries):
    seeds = plan["stages"][phase]["seeds"]
    data = {}
    for r in entries:
        for role in r["budgets"]:
            key = (r["system"], r["arm"], r["seed"], r["panel"], role)
            require(key not in data, "duplicate budget record")
            data[key] = r["metrics"]
    for question, effect in report["effects"].items():
        system = effect["system"]
        spec = plan["systems"][system]
        panel = spec["primary"]
        identical(panel, effect["panel"], "registered primary panel")
        rows = inputs[spec["input"]][panel]
        if plan["study"] == "trees":
            groups = [tuple(r["template"]) for r in reference[spec["input"]][panel]]
        else:
            groups = [str(r["alpha2" if system == "graph" else "k"]) for r in rows]
        values = {}
        for arm in (effect["first"], effect["second"]):
            items = [
                data[(system, arm, seed, panel, effect["budget"])][effect["endpoint"]]
                for seed in seeds
            ]
            values[arm] = (
                np.asarray(items, float)
                .reshape(len(seeds), len(groups), spec.get("views", 4))
                .mean(-1)
            )
        if any(not np.isfinite(x).all() for x in values.values()):
            identical(effect["status"], "incomplete", question)
            require(not effect["favorable_interval"], "missing coverage")
            continue
        higher = effect["direction"] == "higher"
        result = dict(effect, supported=(effect["mean"] > 0 if higher else effect["mean"] < 0))
        recount(question, result, seeds, plan["bootstrap"], values, groups)
        lower, upper = effect["interval"]
        identical(
            effect["favorable_interval"],
            lower > 0 if higher else upper < 0,
            "interval classification",
        )
    return data


def check_pilot(plan, ledger, records, report):
    chosen = read(ledger.parent / "selection.json")
    identical(chosen, report["selection"], "pilot choice")
    means = table(ledger / "evaluation/means.csv")
    for system, spec in plan["systems"].items():
        eligible = dict(zip(("light", "joint", "heavy"), plan["head"]["weights"], strict=True))
        key = spec.get("endpoint", "state_nrmse")
        scores = {
            r["arm"]: float(r[key])
            for r in means
            if r["system"] == system and r["panel"] == spec["primary"] and r["arm"] in eligible
        }
        pick = min(
            eligible, key=lambda k: (-scores[k] if key == "joint" else scores[k], eligible[k])
        )
        identical(eligible[pick], chosen["weights"][system], "selected weight")
        cpu = {
            arm: median(
                r["snapshot_cpu_s"]["last"]
                for r in records
                if r["name"] == f"{system}-{pick if arm == 'joint' else arm}"
            )
            for arm in ARMS
        }
        for arm, cost in cpu.items():
            steps = plan["training"]["steps"]
            identical(
                chosen["prefixes"][f"{system}-{arm}"],
                max(1, round(steps * min(cpu.values()) / cost)),
                "CPU prefix",
            )


def verify_clock(path, truth, rows, system, dt):
    metrics = states(path, truth)
    x, y = (a[:, :, 0] - 1j * a[:, :, 1] for a in (path, truth))
    diff = np.angle(x * y.conj())[:, 1:]
    chord = 4 * np.sin(diff / 2) ** 2
    good = (abs(x) > 1e-6) & (abs(y) > 1e-6)
    metrics["circular_mse"] = np.where(good[:, 1:], chord, 4).mean(1)
    tau, true = (np.unwrap(np.angle(v), axis=1) for v in (x, y))
    ok = (
        good.all(1)
        & (abs(np.diff(tau, axis=1)) < np.pi / 2).all(1)
        & (abs(np.diff(true, axis=1)) < np.pi / 2).all(1)
    )
    d = tau[:, -1] - tau[:, 0] - true[:, -1] + true[:, 0]
    metrics["absolute_drift"] = np.where(ok, abs(d), np.nan)
    metrics["frequency_error"] = metrics["absolute_drift"] / (dt * (x.shape[1] - 1))
    e = np.square(abs(x)) / 2
    e *= np.repeat([np.sqrt(row["k"] / 100) for row in rows], 4)[:, None]
    if system == "duffing":
        e += x.real**4 / 4
    if system in ("damped", "driven"):
        v = -x.imag
        t0 = np.repeat([r["drive"] * np.pi / 1e6 for r in rows], 4)[:, None]
        t = t0 + dt * np.arange(path.shape[1])
        power = -0.2 * v**2 if system == "damped" else 0.3 * v * np.cos(2 * t)
        work = np.cumsum((power[:, :-1] + power[:, 1:]) * (dt / 2), 1)
        imbalance = abs(e[:, 1:] - e[:, :1] - work)
        metrics["work_balance_mae"] = imbalance.mean(1)
        metrics["work_balance_final"] = imbalance[:, -1]
    metrics["true_energy_drift"] = drift(e)
    return metrics


def verify_raw(plan, phase, archive, ledger, inputs, reference, entries):
    manifest = read(ledger / "evaluation/inference.json")
    selected = {
        (r["system"], r["arm"], r["seed"], str(r["steps"]), r["panel"]): r for r in entries
    }
    require(len(selected) == len(entries), "duplicate raw entry")
    trials = 0
    for name, record in manifest.items():
        path = archive / f"predictions-{phase}" / f"{name}.json.gz"
        identical(hash_file(path), record["file_sha256"], name)
        outputs = read(path)["outputs"]
        identical(digest(outputs), record["outputs_sha256"], "payload")
        system, arm, tail = name.split("-")
        if arm == "reference":
            arm, seed = tail, 0
        else:
            seed = int(tail)
        source = plan["systems"][system]["input"]
        for step, blocks in outputs.items():
            for split, raw in blocks.items():
                sample = selected.pop((system, arm, seed, step, split))
                rows = inputs[source][split]
                if plan["study"] == "trees":
                    values = check_trees(
                        raw["answers"], rows, reference[source][split], sample["metrics"]
                    )
                else:
                    pred, truth = decode(raw["path"]), decode(reference[source][split])
                    values = (
                        graph(pred, truth, rows)
                        if system == "graph"
                        else verify_clock(pred, truth, rows, system, plan["clock"]["dt"])
                    )
                for metric, computed in values.items():
                    target = np.asarray(sample["metrics"][metric], float)
                    mask = np.isfinite(target)
                    require((mask == np.isfinite(computed)).all(), "coverage")
                    close(target[mask], computed[mask], metric, tol=5e-10)
                if seed:
                    x = decode(raw["codes"]["current"])
                    center = x - x.mean(0)
                    expected = sample["latent"]["codes"]["raw"]
                    close(np.mean(center**2), expected["mean_variance"], "variance")
                    singular = np.linalg.svd(center, compute_uv=False)
                    eig = singular**2 / len(x)
                    close(eig, expected["spectrum"][: len(eig)], "spectrum", tol=1e-10)
                trials += len(next(iter(values.values())))
    require(not selected, "unreported samples")
    return trials


def verify(name, phase, archive=None):
    plan = read(Path(f"configs/jepa_{name}.json"))
    root = ROOT / name
    design = root / "design"
    index = read(design / "index.json")
    identical(digest(plan), index["config_sha256"], "config")
    data = {}
    for kind in ("inputs", "development", "banks", "reference"):
        key = f"{phase}_{kind}"
        data[kind] = read(design / f"{key}.json.gz")
        identical(digest(data[kind]), index["records"][key], key)
    ledger = root / phase
    lock, records, report = load(ledger)
    verify_fit(plan, phase, records, data["banks"], archive)
    entries = read(ledger / "evaluation/observations.json.gz")
    identical(digest(entries), report["observation_sha256"], "first observations")
    identical(digest(data["inputs"]), report["inputs_sha256"], "inputs")
    identical(digest(data["reference"]), report["reference_sha256"], "reference")
    recount_metrics(plan, phase, data["inputs"], data["reference"], report, entries)
    if phase == "pilot":
        check_pilot(plan, ledger, records, report)
    total = (
        verify_raw(plan, phase, archive, ledger, data["inputs"], data["reference"], entries)
        if archive
        else None
    )
    return {
        "study": name,
        "stage": phase,
        "fits": len(records),
        "updates": lock["updates"],
        "checkpoints": lock["checkpoints"],
        "comparisons": len(report["effects"]),
        "regraded": total,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--study")
    parser.add_argument("--stage", choices=("pilot", "confirm"))
    args = parser.parse_args()
    for folder in sorted(ROOT.iterdir()):
        if not (folder / "design").is_dir() or (args.study and folder.name != args.study):
            continue
        for stage in (args.stage,) if args.stage else ("pilot", "confirm"):
            print(
                verify(
                    folder.name, stage, args.archive / folder.name if args.archive else None
                ),
                flush=True,
            )
