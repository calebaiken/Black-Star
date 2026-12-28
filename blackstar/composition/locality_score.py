"""Log role extraction separately from each binary choice. No derivative solver."""

from collections import defaultdict

import numpy as np
import torch

from ..geometry.records import publish
from ..nano import prompt_ids
from .analysis import paired, summarize, table
from .locality_tasks import inputs
from .readers import copy_roles

PRIMARY = {
    "E1": ("subtree", "global", "combo", "shift"),
    "E2": ("subtree", "global", "combo", "joint"),
    "E3": ("subtree", "focus", "combo", "joint"),
    "E4": ("subtree", "global", "novel", "shift"),
}


def jobs(locked):
    return [f"{k}-{i}" for k, i in locked.run.cells]


@torch.no_grad()
def predict(model, prompts, method):
    tags = model(*inputs(prompts, method)).argmax(-1).tolist()
    return [
        copy_roles(p, t[: len(prompt_ids(p))]).record()
        for p, t in zip(prompts, tags, strict=True)
    ]


def infer(locked, data, name):
    method, i = name.split("-")
    model = locked.model(method, int(i))
    return {k: predict(model, [r["prompt"] for r in rows], method) for k, rows in data.items()}


def grade(item, ref):
    fields = {k: item["fields"][k] == v for k, v in ref["fields"].items()}
    route = {k: item[k] == ref[k] for k in ("shift", "product")}
    abstain = any(x is None for x in [*item["fields"].values(), item["shift"], item["product"]])
    return {
        **fields,
        **route,
        "operands": all(fields.values()),
        "route": all(route.values()),
        "joint": all(fields.values()) and all(route.values()),
        "tags": item["tags"] == ref["tags"],
        "abstain": abstain,
    }


def analyze(run, data, fits, fetch, output):
    series = defaultdict(list)
    rows = []
    for method, seed in run.cells:
        result = fetch(f"{method}-{seed}")
        for split, items in data.items():
            for ref, item in zip(items, result[split], strict=True):
                metrics = {k: int(v) for k, v in grade(item, ref).items()}
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "split": split,
                        "group": ref["group"],
                        "predicted_shift": item["shift"],
                        "predicted_product": item["product"],
                        **metrics,
                    }
                )
                for k in ("shift", "joint"):
                    series[method, seed, split, k].append(metrics[k])
    publish(output / "trials.json.gz", rows)
    table(output / "per_seed.csv", summarize(rows, ("method", "seed", "split")))
    table(output / "means.csv", summarize(rows, ("method", "split")))
    seeds = run.plan["stages"][run.stage]["seeds"]
    primary = {}
    for q, (a, b, split, metric) in PRIMARY.items():
        x, y = (np.asarray([series[k, i, split, metric] for i in seeds]) for k in (a, b))
        primary[q] = {
            "first": a,
            "second": b,
            "population": split,
            "endpoint": metric,
            "first_mean": float(x.mean()),
            "second_mean": float(y.mean()),
            **paired(
                x - y,
                seeds,
                run.plan["bootstrap"],
                higher=True,
                strata=[tuple(row["template"]) for row in data[split]],
            ),
        }
    return {
        "primary": primary,
        "seeds": seeds,
        "attempts": len(rows),
        "groups": sum(map(len, data.values())),
    }
