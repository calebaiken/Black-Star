"""Training adapters. Only development descriptors and paired schedules are readable here."""

import random
import time
from dataclasses import asdict
from pathlib import Path

import torch

from ..academy_ii.train import peak_bytes
from ..generalization.partition import sha
from ..guidance.reference import tensor_hash
from ..training import Settings, save
from .data import augment, clock_labels, graph_labels
from .design import STAGES, steps
from .dynamics import OSCILLATORS, methods, objective, predict_segment, transition
from .graphs import GRAPH_METHODS, build_graph, predict
from .records import DESIGN, RECORDS, configuration, locked, read


def conditions(plan: dict) -> dict[str, tuple[str, ...]]:
    graph = plan["graph"]["methods"]
    clock = plan["oscillator"]
    if tuple(clock["systems"]) != OSCILLATORS or tuple(graph) != GRAPH_METHODS:
        raise ValueError("unregistered system or graph")
    options = {"graph": GRAPH_METHODS}
    for system in OSCILLATORS:
        names = clock["open"] if system in ("damped", "driven") else clock["closed"]
        if system == "harmonic":
            names = names + clock["harmonic_extra"]
        if tuple(names) != methods(system):
            raise ValueError("unregistered transition")
        options[system] = tuple(names)
    return options


def cells(plan: dict, stage: str):
    names = [f"{s}_{m}" for s, choices in conditions(plan).items() for m in choices]
    for seed in plan["study"][stage]["seeds"]:
        for name in random.Random(10_000 + seed).sample(names, len(names)):
            yield name, seed


def schedule(stage: str):
    if stage not in STAGES:
        raise ValueError("unknown stage")
    plan = configuration()
    record = {
        "stage": stage,
        "plan_sha256": sha(plan),
        "design_sha256": sha(read(DESIGN / "index.json")),
        "cells": [list(c) for c in cells(plan, stage)],
        "compute": {},
    }
    if stage == "confirm":
        timing = read(RECORDS / "pilot" / "budget.json")
        if timing["plan_sha256"] != sha(plan):
            raise ValueError("wrong pilot plan")
        record["compute"] = timing["steps"]
        if set(record["compute"]) != {c[0] for c in record["cells"]} or not all(
            type(n) == int and 1 <= n <= steps(plan, stage) for n in record["compute"].values()
        ):
            raise ValueError("invalid pilot budget")
    return record


def specification(plan, stage, name, seed):
    if (name, seed) not in set(cells(plan, stage)):
        raise ValueError("unregistered method or seed")
    settings = plan["training"].copy()
    if stage == "smoke":
        settings.update(steps=steps(plan, stage), validate_every=3)
    return Settings(seed=seed, **settings)


def milestones(plan, stage, name):
    if stage == "smoke":
        return {"early": 1, "last": steps(plan, stage)}
    table = {f"step_{k}": k for k in plan["sample_steps"]}
    if stage == "confirm":
        table["compute"] = schedule(stage)["compute"][name]
    return {**table, "last": steps(plan, stage)}


def build(plan, name):
    system, method = name.split("_", 1)
    if system == "graph":
        return build_graph(method)
    return transition(system, method, plan["oscillator"]["width"])


def memory_check():
    peak = peak_bytes()
    if peak >= 3 * 1024**3:
        raise MemoryError("worker reached the 3 GiB ceiling")
    return peak


class GeometryTask:
    def __init__(self, directory: Path, plan: dict, stage: str, name: str, seed: int):
        self.system, self.method = name.split("_", 1)
        self.track = "graph" if self.system == "graph" else "oscillator"
        self.path = directory
        self.options = plan[self.track]
        self.cfg = specification(plan, stage, name, seed)
        self.bank = locked(f"{stage}_banks")[str(seed)]
        data = locked(f"{stage}_development")
        if len(self.bank) != self.cfg.steps:
            raise ValueError("incomplete bank")
        self.milestones = milestones(plan, stage, name)
        samples = data["train"][self.track]
        valid = data["validation"][self.track]
        if self.track == "graph":
            self.train, self.validation = map(graph_labels, (samples, valid))
            label_sha = sha([tensor_hash(x, y) for _, x, y in self.train.values()])
        else:
            self.train = clock_labels(self.system, samples, self.options)
            self.validation = clock_labels(self.system, valid, self.options)
            label_sha = tensor_hash(*self.train)
        self.metadata = {
            "version": plan["version"],
            "stage": stage,
            "name": name,
            "seed": seed,
            "config_sha256": sha(plan),
            "development_sha256": sha(data),
            "labels_sha256": label_sha,
            "bank_sha256": sha(self.bank),
            "snapshots": self.milestones,
        }

    def sample(self, step, cfg, log):
        self.started = time.process_time_ns()
        batch = self.bank[step - 1]
        row_ids = batch[self.track]
        if len(row_ids) != cfg.batch or step != log["step"] + 1:
            raise ValueError("unexpected exposure")
        for i in row_ids:
            key = str(i)
            log["exposure"][key] = log["exposure"].get(key, 0) + 1
        log.setdefault("ordered", []).append(sha(batch))
        self.current = log, step
        return batch

    def loss(self, model, batch):
        ids = torch.tensor(batch[self.track], dtype=torch.long)
        if self.track == "graph":
            offset, all_q, all_f = self.train[batch["n"]]
            index = ids - offset
            if index.min() < 0 or index.max() >= len(all_q):
                raise ValueError("batch crosses graph size")
            q, f = all_q[index], all_f[index]
            if self.method == "augmented":
                q, f = augment(q, f, batch["motion"])
            return (predict(model, q) - f).square().mean(), f.numel()
        t, truth = (value[ids] for value in self.train)
        h = self.options["dt"]
        states = predict_segment(model, t, truth[:, 0], h, self.options["segment"])
        loss = objective(
            self.system, self.method, t, states, truth, h, self.options["auxiliary_weight"]
        )
        return loss, truth[:, 1:].numel()

    def after_update(self, model):
        elapsed = time.process_time_ns() - self.started
        log, step = self.current
        log.setdefault("update_ns", []).append(elapsed)
        if step in self.milestones.values() and step != self.cfg.steps:
            save(
                self.path / f"step_{step}.pt",
                {"step": step, "meta": log["meta"], "model": model.state_dict()},
            )
        if step % self.cfg.validate_every == 0:
            memory_check()

    def validate(self, model):
        if self.track == "graph":
            losses = [
                (predict(model, q) - force).square().mean()
                for _, q, force in self.validation.values()
            ]
            error = torch.stack(losses).mean()
        else:
            t, truth = self.validation
            path = predict_segment(
                model, t, truth[:, 0], self.options["dt"], self.options["segment"]
            )
            error = (path[:, 1:] - truth[:, 1:]).square().mean()
        return {"loss": error.item()}


def verify_metadata(meta: dict, plan: dict, stage: str, name: str, seed: int):
    cfg = specification(plan, stage, name, seed)
    task = meta["task"]
    if (
        meta["settings"] != asdict(cfg)
        or task["config_sha256"] != sha(plan)
        or (task["stage"], task["name"], task["seed"]) != (stage, name, seed)
        or task["version"] != plan["version"]
        or meta["threads"] != 1
        or meta["device"] != "cpu"
        or task["snapshots"] != milestones(plan, stage, name)
    ):
        raise ValueError("incompatible geometry checkpoint")
