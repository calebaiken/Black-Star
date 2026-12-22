"""Paired restoring-force interventions, including a counterfactual on the same signed fits."""

from collections import defaultdict

import numpy as np
import torch

from ..geometry.records import publish
from ..geometry.reference import unpack
from .analysis import paired, summarize, table
from .physics_data import blocks, decode_array, graph_input
from .physics_infer import numbers
from .physics_score import _costs, _graph, _means
from .restoring_tasks import Central

PRIMARY = {
    "F1": ("graph_positive", "graph_offset", "scale"),
    "F2": ("graph_clipped", "graph_signed", "scale"),
    "F3": ("graph_positive", "graph_signed", "far"),
    "F4": ("graph_positive", "graph_message", "scale"),
    "F5": ("graph_positive", "graph_signed", "law"),
}


def jobs(locked):
    return ["control", *(f"{k}-{i}" for k, i in locked.run.cells)]


@torch.no_grad()
def _signs(section, panel, net):
    columns = defaultdict(list)
    for (_, _, rows), array in zip(blocks(section["inputs"]), panel["paths"], strict=True):
        batch, alpha = graph_input(rows)
        q, _ = unpack(decode_array(array))
        b, t, n, d = q.shape
        radius = (q - q.mean(2, keepdim=True)).square().sum((2, 3)).sqrt()
        values = {"spread_ratio": radius.amax(1) / radius[:, 0]}
        if isinstance(net, Central):
            a = batch.edges.repeat_interleave(t, 0)
            delta, c = net.pairs(q.reshape(-1, n, d), a, alpha.repeat_interleave(t, 0))
            # For symmetric pairs, sum_i q_i.F_i = -sum_{i<j} c_ij ||q_i-q_j||².
            virial = -(c * delta.square()).sum((1, 2, 3)).view(b, t) / 2
            negative = ((c[..., 0] < 0).sum((1, 2)) / (a > 0).sum((1, 2)).double()).view(b, t)
            values.update(
                initial_negative=negative[:, 0],
                ever_negative=(negative.amax(1) > 0).double(),
                initial_outward=(virial[:, 0] > 1e-12).double(),
                ever_outward=(virial.amax(1) > 1e-12).double(),
            )
        for key, items in numbers(values).items():
            columns[key].extend(items)
    panel["metrics"].update(columns)


def infer(locked, data, name):
    plan = locked.plan
    settings = plan["network"]
    steps = plan["stages"][locked.stage].get("horizon", settings["horizon"])
    out = {}

    def run(key, roles, net, control=None):
        panels = {}
        for split, section in data["graph"].items():
            sample = _graph(section, settings, steps, net, control, split == "symmetry")
            if split != "symmetry":
                _signs(section, sample, net)
            panels[split] = sample
        out[key] = {"roles": roles, "panels": panels}

    if name == "control":
        for c in ("verlet", "half"):
            run(c, ["control"], None, c)
    else:
        method, label = name.split("-")
        seed = int(label)
        snapshots = defaultdict(list)
        for role, step in locked.fits[method, seed]["snapshots"].items():
            snapshots[step].append(role)
        for step, roles in snapshots.items():
            net = locked.model(method, seed, roles[0])
            run(f"{method}-{seed}/{step}", roles, net)
            if method == "graph_signed":
                # The exact same loaded weights, with only the signed output rectified.
                net.kind = "clipped"
                run(f"graph_clipped-{seed}/{step}", roles, net)
    return out


def _contrast(which, budget, series, test, seeds, plan):
    a, b, panel = PRIMARY[which]
    first, second = (np.array([series[k, i, panel, budget] for i in seeds]) for k in (a, b))
    strata = [(len(r["q"]), r["topology"], r["alpha2"]) for r in test[panel]["inputs"]]
    return {
        "first": a,
        "second": b,
        "population": panel,
        "endpoint": "state_nrmse",
        "budget": budget,
        "first_mean": float(first.mean()),
        "second_mean": float(second.mean()),
        **paired(first - second, seeds, plan["bootstrap"], higher=False, strata=strata),
    }


def analyze(run, data, fits, fetch, output):
    test = data["graph"]
    series, public = {}, {}
    rows, defects = [], []
    calls = paths = extra = 0
    for job in ["control", *(f"{k}-{i}" for k, i in run.cells)]:
        for key, record in fetch(job).items():
            if job == "control":
                method, seed = key, "control"
            else:
                method, i = key.split("/")[0].split("-")
                seed = int(i)
            saved = {"roles": record["roles"], "panels": {}}
            public[key] = saved
            for split, panel in record["panels"].items():
                saved["panels"][split] = {k: v for k, v in panel.items() if k != "paths"}
                n = len(test[split]["inputs"])
                common = {"method": method, "seed": seed, "n": n}
                if split == "symmetry":
                    for view, scores in panel["symmetry"].items():
                        if any(len(v) != n or None in v for v in scores.values()):
                            raise ValueError("unresolved fixture")
                        for role in record["roles"]:
                            defects.append(
                                {
                                    **common,
                                    "view": view,
                                    "budget": role,
                                    **{k: max(v) for k, v in scores.items()},
                                }
                            )
                    continue
                metrics = panel["metrics"]
                values = _means(metrics, n)
                if method in ("graph_positive", "graph_clipped") and values["ever_negative"]:
                    raise ArithmeticError("violated radial sign restriction")
                for role in record["roles"]:
                    rows.append({**common, "split": split, "budget": role, **values})
                    series[method, seed, split, role] = metrics["state_nrmse"]
                paths += n
                calls += panel["evaluations"]
                if "ever_outward" in metrics:
                    extra += panel["evaluations"] // 2 + n
    seeds = run.plan["stages"][run.stage]["seeds"]
    table(output / "per_seed.csv", rows)
    table(output / "means.csv", summarize(rows, ("method", "budget", "split")))
    table(output / "symmetry.csv", defects)
    table(output / "budgets.csv", _costs(fits))
    publish(output / "trajectories.json.gz", public)
    equivariance = max(
        max(r["map_normalized"], r["force_normalized"])
        for r in defects
        if r["method"] != "graph_message"
    )

    def contrasts(role):
        return {q: _contrast(q, role, series, test, seeds, run.plan) for q in PRIMARY}

    return {
        "primary": contrasts("last"),
        "seeds": seeds,
        "sensitivity": contrasts("cpu") if run.stage == "confirm" else {},
        "trajectories_excluding_aliases": paths,
        "rollout_evaluations": calls,
        "pair_diagnostics": extra,
        "equivariance_max": equivariance,
        "within_limit": equivariance <= 1e-10,
    }
