"""Reconstruct the four family schedules without importing the training package.

The last-visit analysis is exploratory. Only frozen schedules and training
records are inputs. No held-out labels or model files are needed.
"""

import argparse
import hashlib
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

from .audit_academy_followup import read

# The training catalogue has 160 addition rows, then 160 equations and
# 160 derivatives. Each contiguous run of 100 batches uses one family.
FAMILIES = {"A": "add", "L": "linear", "P": "power"}
FIXED = {"flat": 0.0005515, "start": 0.001}


def digest(data):
    text = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def permutations(seed):
    """Construct permutations of the bank indices rather than copying minibatches."""
    mixed = list(range(300))
    random.Random(f"schedule/{seed}").shuffle(mixed)
    streams = [iter([i for i in mixed if i // 100 == j]) for j in range(3)]
    replay = []
    rng = random.Random(f"replay/{seed}")
    for phase in [[0] * 75, [0] * 15 + [1] * 85, [0] * 10 + [1] * 15 + [2] * 100]:
        rng.shuffle(phase)
        replay.extend(next(streams[j]) for j in phase)
    return {
        "shuffle": mixed,
        "strict": sorted(mixed, key=lambda i: i // 100),
        "reverse": sorted(mixed, key=lambda i: i // 100, reverse=True),
        "replay": replay,
    }


def timeline(bank, order):
    if sorted(order) != list(range(300)) or len(bank) != 300:
        raise ValueError("expected a permutation of all 300 batches")
    visits = Counter()
    last = {}
    path = []
    for step, i in enumerate(order, 1):
        batch = bank[i]
        if (
            len(set(batch)) != 16
            or len(batch) != 16
            or any(type(k) is not int or k // 160 != i // 100 for k in batch)
        ):
            raise ValueError("bank family or batch membership changed")
        path.append("ALP"[i // 100])
        visits.update(batch)
        last.update(dict.fromkeys(batch, step))
    if visits != Counter(dict.fromkeys(range(480), 10)):
        raise ValueError("unmatched prompt exposure")
    trace = "".join(path)
    result = {"trace": trace}
    for j, (symbol, family) in enumerate(FAMILIES.items()):
        gaps = [300 - last[i] for i in range(160 * j, 160 * (j + 1))]
        result[family] = {
            "batches": trace.count(symbol),
            "final_25": trace[-25:].count(symbol),
            "updates_since_family": min(gaps),
            "mean_updates_since_prompt": mean(gaps),
            "max_updates_since_prompt": max(gaps),
        }
    return result


def check_fit(fit, expected, initial, profile, trace):
    task = fit["meta"]["task"]
    if (
        task["initial_sha256"] != initial
        or fit["step"] != 300
        or fit["answer_tokens"] != 22400
        or fit["supervised_tokens"] != 22400
        or fit["presentations"] != 4800
        or any(task[k] != expected[k] for k in ("ordered_sha256", "multiset_sha256"))
    ):
        raise ValueError("weights, order or supervision changed")
    if profile in FIXED:
        rates = [FIXED[profile]] * 300
        if fit["lr_sha256"] != digest(rates):
            raise ValueError("one or more logged constant rates changed")
    else:
        rates = [0.00055 + 0.00045 * math.cos(i * math.pi / 300) for i in range(300)]
    for symbol, family in FAMILIES.items():
        total = math.fsum(lr for ch, lr in zip(trace, rates, strict=True) if ch == symbol)
        if not math.isclose(fit["rate"]["family"][family], total, rel_tol=1e-12):
            raise ValueError("family sum of learning rates changed")


def equation_block(fits):
    """Both blocked arms end the same sequence of 100 equation batches at step 200."""
    result = {}
    steps = [200, 225, 250, 275, 300]
    for model in ("small", "nano", "rotary"):
        for profile in ("flat", "start", "cosine"):
            row = result[f"{model}_{profile}"] = {"steps": steps}
            differences = {}
            for order in ("strict", "reverse"):
                curves = [
                    {p["step"]: p for p in fits[f"{model}_{order}_{profile}-{s}"]["curve"]}
                    for s in range(7, 12)
                ]
                differences[order] = [
                    c[300]["linear_loss"] - c[200]["linear_loss"] for c in curves
                ]
                row[order] = {
                    "positive_seeds": [
                        sum(c[t]["linear_exact"] > 0 for c in curves) for t in steps
                    ],
                    "accuracy": [mean(c[t]["linear_exact"] for c in curves) for t in steps],
                    "loss": [mean(c[t]["linear_loss"] for c in curves) for t in steps],
                }
            delta = [a - b for a, b in zip(differences["strict"], differences["reverse"])]
            row["loss_increase_strict_minus_reverse"] = {
                "values": delta,
                "mean": mean(delta),
                "sd": stdev(delta),
            }
    return result


def audit(root):
    design, banks = read(root / "design.json"), read(root / "exposure.json.gz")
    training, fits = read(root / "training_audit.json"), read(root / "training.json.gz")
    if (
        digest(banks["banks"]) != design["bank_sha256"]
        or digest(banks["plans"]) != design["exposure_sha256"]
        or digest(design) != training["design_sha256"]
        or digest(fits) != training["fits_sha256"]
    ):
        raise ValueError("inconsistent banks or training data")
    result = {"stage": "post hoc", "study_sha256": digest(training), "seeds": {}}
    checked = set()
    for seed, plan in zip(range(7, 12), banks["plans"], strict=True):
        if seed != plan["seed"]:
            raise ValueError("seed order changed")
        bank = banks["banks"][str(seed)]
        orders = result["seeds"][str(seed)] = {}
        schedules = permutations(seed)
        if schedules["strict"][100:200] != schedules["reverse"][100:200]:
            raise ValueError("unmatched equation block")
        for name, order in schedules.items():
            row = orders[name] = timeline(bank, order)
            saved = plan["plans"][name]
            if (
                digest([bank[i] for i in order]) != saved["ordered_sha256"]
                or digest(sorted(bank)) != saved["multiset_sha256"]
            ):
                raise ValueError("reconstructed batch sequence disagrees with commitment")
            for model in ("small", "nano", "rotary"):
                initial = fits[f"{model}_shuffle_flat-{seed}"]["meta"]["task"]["initial_sha256"]
                for profile in ("flat", "start", "cosine"):
                    cell = f"{model}_{name}_{profile}-{seed}"
                    check_fit(fits[cell], saved, initial, profile, row["trace"])
                    checked.add(cell)
    if len(checked) != 180:
        raise ValueError("missing decoder condition")
    result["fits"] = len(checked)
    result["equations"] = equation_block(fits)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    args = parser.parse_args()
    report = audit(args.records)
    with args.output.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(report, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("Reconciled", report["fits"], "decoder fits with the frozen banks")
