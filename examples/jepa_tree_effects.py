"""Secondary X contrasts on common examples. Resample whole templates for sensitivity."""

import argparse
from pathlib import Path

import numpy as np

from blackstar.composition.analysis import paired
from blackstar.geometry.records import publish, read, require_hash
from blackstar.jepa.design import Study


def differences(x, seeds, config, groups, *, fixed):
    templates = tuple(dict.fromkeys(groups))
    mask = np.array(groups)
    means = np.stack([x[:, mask == t].mean(1) for t in templates], axis=1)
    if not np.allclose(means.mean(1), x.mean(1), rtol=0, atol=1e-12):
        raise ValueError("sensitivity assumes balanced templates")
    scores = (
        paired(x, seeds, config, higher=True, strata=groups)
        if fixed
        else paired(means, seeds, config, higher=True)
    )
    scores.pop("supported")
    scores["per_template"] = dict(zip(templates, means.mean(0).tolist(), strict=True))
    return scores


def study(stage, output):
    experiment = Study("trees")
    plan = experiment.plan()
    folder = experiment.root / stage / "evaluation"
    observations = read(folder / "observations.json.gz")
    analysis = read(folder / "analysis.json")
    require_hash(observations, analysis["observation_sha256"], "first tree scores")
    inputs = experiment.data(stage, "inputs")
    labels = experiment.data(stage, "reference")
    if inputs["strict"] != inputs["bridge"] or labels["strict"] != labels["bridge"]:
        raise ValueError("unmatched tests")
    groups = [".".join(map(str, r["template"])) for r in labels["strict"]["combo"]]
    data = {
        (r["system"], r["arm"], r["seed"], b): r["metrics"]
        for r in observations
        if r["panel"] == "combo"
        for b in r["budgets"]
    }
    seeds = plan["stages"][stage]["seeds"]
    config = plan["bootstrap"]

    def values(system, arm, key, budget="last"):
        return np.array([data[system, arm, seed, budget][key] for seed in seeds], float)

    bridge = {}
    for arm in ("base", "joint"):
        for key in ("joint", "shift", "product", "operands", "verified"):
            delta = values("bridge", arm, key) - values("strict", arm, key)
            bridge[f"{arm}.{key}"] = {
                "conditional": differences(delta, seeds, config, groups, fixed=True),
                "whole_template": differences(delta, seeds, config, groups, fixed=False),
            }
    sensitivity = {}
    for key, score in analysis["effects"].items():
        panel, metric, budget = (score[k] for k in ("system", "endpoint", "budget"))
        a, b = (values(panel, score[arm], metric, budget) for arm in ("first", "second"))
        sensitivity[key] = differences(a - b, seeds, config, groups, fixed=False)
        if abs(score["mean"] - sensitivity[key]["mean"]) > 1e-12:
            raise ArithmeticError("mean changed under grouping")
    publish(output, {"bridge_minus_strict": bridge, "registered_by_template": sensitivity})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    study(args.stage, args.output)
