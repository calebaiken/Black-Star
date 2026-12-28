"""Replay the released paired resamples with integer counts from the external files.

This diagnostic uses NumPy's registered random stream, literal decoder matches,
and the standard-library field and rounding references. No model or symbolic
grader is loaded. It applies to the two archived panels where all verified
direct successes were literal.
"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from .academy_followup_holdouts import external
from .audit_academy_answers import DECODERS
from .audit_academy_followup import key, nearest_even, predictions, read, reference
from .check_academy_followup import files
from .check_artifacts import compare

SEEDS = (7, 8, 9, 10, 11)
N = 5000
MASS = math.lcm(46, 96, 25)
CONDITIONS = {
    "parameter": DECODERS,
    "fields": {"varied", "canonical", "digits", "classes"},
    "decrement": {"original", "crossed", "linear"},
    "decrement_wide": {"original", "crossed", "linear"},
}


def design(params, prompts):
    """Return integer multiplicities for sums, crossed equations and derivatives."""
    rng = np.random.default_rng(71391)
    groups = defaultdict(list)
    for i, (family, label) in params.items():
        groups[family].append((i, label))

    def draw(keys, size):
        ids = list(dict.fromkeys(keys))
        if len(ids) != size:
            raise ValueError("group support changed")
        counts = rng.multinomial(size, [1 / size] * size, N)
        return counts[:, [ids.index(k) for k in keys]]

    add, equations, powers = (groups[f] for f in ("add", "linear", "power"))
    pair = [prompts[i].split("=")[0] for i, _ in equations]
    root = [value for _, value in equations]
    if len(set(zip(pair, root, strict=True))) != len(pair):
        raise ValueError("reused equation cell")
    sums = draw([value for _, value in add], 23)
    linear = draw(pair, 12) * draw(root, 8)
    power = draw(powers, 25)
    suffixes = draw(list(range(16)), 16)
    parts = []
    for matrix, size in zip((sums, linear, power), (46, 96, 25), strict=True):
        if matrix.shape[1] != size or not np.all(matrix.sum(1) == size):
            raise ValueError("wrong resampled denominator")
        parts.append(matrix * (MASS // size))
    return add + equations + powers, np.column_stack(parts), suffixes


def series(trials, weights, scale):
    """Concatenate per-seed scores and resamples as integer numerators."""
    a = np.asarray(trials, dtype=np.int64)
    point = a @ scale * len(SEEDS)
    return np.concatenate([point, weights @ a.sum(axis=0)])


def panel_draws(folder, panel, report):
    path = folder / panel / "panel.jsonl"
    params, central = reference(path)
    prompts = {}
    for line in path.read_bytes().splitlines():
        row = json.loads(line)
        if row["split"] == "parameter":
            prompts[key(row["prompt"])] = row["prompt"]
    order, parameter, suffixes = design(params, prompts)
    central_items = sorted(central.items(), key=lambda item: item[1])
    if len({a for a, n, b in central.values()}) != 16:
        raise ValueError("incomplete central blocks")
    logs = folder / f"logs-{panel}"
    raw = {}
    supplied = {
        s: {tuple(r["input"]): r for r in read(logs / f"supplied-{s}.json.gz")} for s in SEEDS
    }
    if {k: set(v) for k, v in report["estimates"].items()} != CONDITIONS:
        raise ValueError("unexpected or missing method")
    for endpoint, methods in CONDITIONS.items():
        raw[endpoint] = {}
        for method in sorted(methods):
            trials = []
            for seed in SEEDS:
                if endpoint == "parameter":
                    out = predictions(logs / f"{method}-{seed}.jsonl")
                    bits = [out[i].get("text") == label for i, label in order]
                elif endpoint == "fields":
                    out = predictions(logs / f"reader_{method}-{seed}.jsonl")
                    bits = [
                        out[i]["fields"]
                        == {
                            "coefficient": str(a),
                            "degree": str(n),
                            "offset": "3",
                            "variable": "x",
                        }
                        for i, (a, n, _) in central_items
                    ]
                else:
                    b = {"decrement": 3, "decrement_wide": 314}[endpoint]
                    bits = [
                        nearest_even(supplied[seed][a, n, b][method][1]) == n - 1
                        for _, (a, n, _) in central_items
                    ]
                trials.append(bits)
            if endpoint == "parameter":
                scale = np.repeat([MASS // k for k in (46, 96, 25)], [46, 96, 25])
                values = series(trials, parameter, scale)
            else:
                grouped = np.asarray(trials).reshape(len(SEEDS), 16, 3).sum(axis=2)
                values = series(grouped, suffixes, np.ones(16, dtype=np.int64))
            raw[endpoint][method] = values
    return raw


def effect(raw, name, pair):
    if name == "wide_minus_base":
        return effect(raw, "decrement_wide", pair) - effect(raw, "decrement", pair)
    if name == "order_by_rate":
        if not pair.endswith("-cosine"):
            raise ValueError("expected a comparison with decay")
        left, right = pair.removesuffix("-cosine").split("-")
        model = left.split("_")[0]
        order, policy = right.split("_")
        return effect(raw, "parameter", f"{left}_{policy}-{model}_{right}") - effect(
            raw, "parameter", f"{left}_cosine-{model}_{order}_cosine"
        )
    if pair in raw[name]:
        return raw[name][pair]
    first, second = pair.split("-")
    return raw[name][first] - raw[name][second]


def check(values, denominator, expected):
    """Linear quantile interpolation at ranks (N-1)/40 and 39(N-1)/40."""
    points = [int(v) / denominator for v in values[: len(SEEDS)]]
    draws = sorted(map(int, values[len(SEEDS) :]))
    if len(draws) != N:
        raise ValueError("wrong draw count")

    def quantile(p):
        i, r = divmod((N - 1) * p, 40)
        return ((40 - r) * draws[i] + r * draws[i + 1]) / (40 * denominator)

    observed = [*points, mean(points), stdev(points), quantile(1), quantile(39)]
    recorded = [*expected["values"], expected["mean"], expected["sd"], *expected["group95"]]
    if (
        len(expected["values"]) != len(SEEDS)
        or len(expected["group95"]) != 2
        or not all(
            math.isclose(a, b, rel_tol=0, abs_tol=1e-12)
            for a, b in zip(observed, recorded, strict=True)
        )
    ):
        raise ValueError("seed values, spread or interval differ from raw responses")


def audit(folder, records):
    folder = external(folder)
    if compare(folder, files(records, private=True))["errors"]:
        raise ValueError("external bytes changed")
    checked = 0
    for panel in "AB":
        r = read(records / panel / "summary.json")
        if r["resampling"] != {"draws": N, "seed": 71391} or tuple(r["seeds"]) != SEEDS:
            raise ValueError("resampling settings changed")
        for label, endpoint, a, b in (
            ("order", "parameter", "small_strict_flat", "small_shuffle_flat"),
            ("extraction", "fields", "digits", "varied"),
            ("arithmetic", "decrement", "crossed", "original"),
        ):
            expected = r["differences"][endpoint][f"{a}-{b}"]
            if r["primary"][label] != {"endpoint": endpoint, "left": a, "right": b, **expected}:
                raise ValueError("primary reference changed")
        raw = panel_draws(folder, panel, r)
        for kind in ("estimates", "differences"):
            for name, conditions in r[kind].items():
                scale = 3 * MASS if name in ("parameter", "order_by_rate") else 48
                for pair, expected in conditions.items():
                    check(effect(raw, name, pair), scale * len(SEEDS), expected)
                    checked += 1
    if checked != 230:
        raise ValueError("incomplete estimates")
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("external", type=Path)
    parser.add_argument("--records", type=Path, default=Path("results/academy_ii_followup"))
    opts = parser.parse_args()
    print(audit(opts.external, opts.records), "paired intervals and seed summaries matched")
