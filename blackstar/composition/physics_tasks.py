"""NOETHER and COSMOS supervised fits. Evaluation trajectories are separate commitments."""

import statistics

import torch

from ..generalization.partition import sha
from ..training import Settings
from .frequency import OBJECTIVES, HarmonicRate
from .interactions import GRAPHS, Interaction
from .physics_data import blocks, clock_input, decode_array, graph_input
from .potentials import FAMILIES, PotentialMap


def names(plan):
    if (
        tuple(plan["objectives"]) != OBJECTIVES
        or tuple(plan["graphs"]) != GRAPHS
        or tuple(plan["potentials"]) != FAMILIES
    ):
        raise ValueError("unregistered mechanical study")
    return (
        [f"{mode}_{kind}" for mode in ("force", "rollout") for kind in FAMILIES]
        + [f"{mode}_{kind}" for mode in ("unit", "variable") for kind in OBJECTIVES]
        + [f"graph_{kind}" for kind in GRAPHS]
    )


def build(plan, name):
    mode, kind = name.split("_")
    if mode == "graph":
        return Interaction(kind)
    if mode in ("unit", "variable"):
        return HarmonicRate(kind)
    if mode in ("force", "rollout"):
        return PotentialMap(kind)
    raise ValueError("unknown model")


def fixed(development):
    """Scalar least squares H=cI on development states, irrespective of k."""
    output = {}
    for system in ("unit", "variable"):
        data = development[system]["train"]
        energy = decode_array(data["targets"]["energy"])
        start, _ = clock_input(data["inputs"], system)
        i = start.square().sum(1, keepdim=True) / 2
        output[system] = {"slope": float((i * energy).sum() / i.square().sum())}
    return output


def budget(plan, records):
    """Match the minimum median pilot CPU spend within each physical system."""
    table = {}
    for name in names(plan):
        rows = [r["snapshot_cpu_s"]["last"] for r in records if r["name"] == name]
        if len(rows) != len(plan["stages"]["pilot"]["seeds"]) or min(rows) <= 0:
            raise ValueError("missing timing data")
        table[name] = statistics.median(rows)
    costs = {r["name"]: r["extra"]["system"] for r in records}
    target = {s: min(t for k, t in table.items() if costs[k] == s) for s in set(costs.values())}
    steps = plan["training"]["steps"]
    return {
        "config_sha256": sha(plan),
        "median_update_cpu_s": table,
        "targets_s": target,
        "prefixes": {
            k: max(1, min(steps, round(steps * target[costs[k]] / t))) for k, t in table.items()
        },
    }


def _data(system, section):
    rows = section["inputs"]
    if system == "graph":
        groups = {}
        for n, offset, block in blocks(rows):
            batch, alpha = graph_input(block)
            labels = decode_array(section["targets"][str(n)]["force"])
            groups[n] = (offset, (batch.q, batch.edges, alpha, labels))
        return groups
    return (
        *clock_input(rows, system),
        {k: decode_array(v) for k, v in section["targets"].items()},
    )


class PhysicsTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        options = plan["training"].copy()
        if stage == "smoke":
            options.update(steps=plan["stages"][stage]["steps"], validate_every=2)
        self.cfg = Settings(seed=seed, **options)
        self.mode, self.kind = name.split("_")
        graph = self.mode == "graph"
        system = self.mode if self.mode in ("graph", "unit", "variable") else "duffing"
        self.bank = banks["graph" if graph else "clock"]
        self.milestones = {"last": self.cfg.steps}
        if self.mode in ("force", "rollout"):
            self.milestones["equal_forces"] = self.cfg.steps // (
                4 if self.mode == "rollout" else 1
            )
        if stage == "confirm":
            self.milestones["cpu"] = prefixes[name]
        self.h = plan["clock"]["dt"]
        self.times = torch.tensor(plan["clock"]["targets"], dtype=torch.float64) * self.h
        rows = development[system]
        self.train, self.validation = (_data(system, rows[k]) for k in ("train", "validation"))
        self.extra = {
            "system": system,
            "force_calls_per_start": 4
            if self.mode == "rollout"
            else int(graph or self.mode == "force"),
            "rate_net_calls_per_start": int(system in ("unit", "variable")),
        }
        if graph:
            self.sizes = [len(r["q"]) for r in rows["train"]["inputs"]]
            self.supervised = [2 * n for n in self.sizes]
            if any(len({self.sizes[i] for i in batch}) != 1 for batch in self.bank):
                raise ValueError("mixed graph sizes within a minibatch")
        else:
            count = {"rollout": 4, "multi": len(self.times) * 2, "short": 2}
            self.supervised = [count.get(self.mode, count.get(self.kind, 1))] * len(
                self.train[0]
            )

    def _objective(self, model, data, idx):
        z, k, y = data
        z, k = z[idx], k[idx]
        if self.mode == "force":
            return (model.force(z[:, :1]) - y["force"][idx]).square().mean()
        if self.mode == "rollout":
            a = model(z, self.h)
            states = torch.stack((a, model(a, self.h)), 1)
            return (states - y["states"][idx]).square().mean()
        return model.loss(z, k, y["energy"][idx], y["omega"][idx], self.times, y["states"][idx])

    def loss(self, model, indices, step):
        if self.mode == "graph":
            offset, block = self.train[self.sizes[indices[0]]]
            local = [i - offset for i in indices]
            q, edges, context, target = (x[local] for x in block)
            return (model(q, edges, context) - target).square().mean(), target.numel()
        loss = self._objective(model, self.train, indices)
        return loss, len(indices) * self.supervised[0]

    def validate(self, model):
        if self.mode == "graph":
            scores = [
                (model(x, a, k) - y).square().mean()
                for _, (x, a, k, y) in self.validation.values()
            ]
            loss = torch.stack(scores).mean()
        else:
            loss = self._objective(model, self.validation, slice(None))
        return {"loss": loss.item()}


def task(*args):
    return PhysicsTask(*args)


def audit(stage, fits, plan):
    for seed in plan["stages"][stage]["seeds"]:
        rows = {r["name"]: r for r in fits if r["seed"] == seed}
        for group in (
            ["graph_" + k for k in GRAPHS],
            ["unit_" + k for k in OBJECTIVES] + ["variable_" + k for k in OBJECTIVES],
            [m + "_" + k for m in ("force", "rollout") for k in FAMILIES],
        ):
            for field in ("order_sha256", "rates_sha256", "presentations", "exposure_sha256"):
                if len({rows[k][field] for k in group}) != 1:
                    raise ValueError("different rates, order or exposures")
        paired = [
            ["graph_" + k for k in ("directed", "symmetric", "potential")],
            [m + "_" + k for m in ("variable", "unit") for k in OBJECTIVES],
            *[["force_" + k, "rollout_" + k] for k in FAMILIES],
        ]
        for methods in paired:
            if len({rows[k]["initial_sha256"] for k in methods}) != 1:
                raise ValueError("inconsistent pairing")
        if {rows["graph_" + k]["parameters"] for k in GRAPHS} != {1010}:
            raise ValueError("parameter mismatch")
        if (
            len(
                {
                    r["snapshots"]["equal_forces"] * r["extra"]["force_calls_per_start"]
                    for r in rows.values()
                    if "equal_forces" in r["snapshots"]
                }
            )
            != 1
        ):
            raise ValueError("training force budgets differ")
