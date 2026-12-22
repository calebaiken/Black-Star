"""Reuse the composition fit, resume, validation and locking machinery with JEPA adapters."""

from __future__ import annotations

import argparse
import random
from dataclasses import asdict
from importlib import import_module
from pathlib import Path

import torch

from ..composition.train import Adapter, seal, sweep
from ..generalization.partition import sha
from ..generalization.train import digest_weights
from ..geometry.records import read
from ..training import Settings, load
from .auxiliary import Auxiliary, Predictive, attach
from .design import ARMS, PILOT, STAGES, STUDIES, Study
from .diagnostics import gradients


def backbone(model):
    return model.backbone if isinstance(model, Predictive) else model


def options(plan, name):
    system, arm = name.split("-")
    head = plan["head"]
    mode = arm if arm in ("observable", "detached", "shuffled") else "joint"
    weight = plan["selection"]["weights"][system]
    if arm == "base":
        weight = 0.0
    elif arm in PILOT:
        weight = head["weights"][0 if arm == "light" else -1]
    return Auxiliary(weight, mode, None if arm == "stop" else head["decay"], head["width"])


def lags(spec, horizons):
    return torch.tensor(horizons, dtype=torch.float64) / max(spec["horizons"])


def expand_shuffle(permutation, batch_size):
    """Keep edge sequences together when each graph contributes several examples."""
    if batch_size % len(permutation):
        raise ValueError("incomplete group")
    width = batch_size // len(permutation)
    return torch.arange(batch_size).view(-1, width)[permutation].flatten()


class Work:
    def __init__(self, run, name, seed):
        plan = run.plan
        self.name = name
        self.interface = run.interface
        self.system, self.arm = name.split("-")
        self.config = options(plan, name)
        self.spec = spec = plan["systems"][self.system]
        opts = plan["training"].copy()
        if run.stage == "smoke":
            opts.update(steps=plan["stages"]["smoke"]["steps"], validate_every=2)
        self.cfg = Settings(seed=seed, **opts)
        bank = run.banks[str(seed)]
        self.bank, self.permutations = bank["order"], bank["shuffle"]
        self.milestones = {"last": self.cfg.steps}
        if run.stage != "pilot":
            self.milestones["cpu"] = plan["selection"]["prefixes"][name]
        self.train, self.validation = run.datasets[self.system]
        self.supervised = self.train.labels
        self.horizons = spec["horizons"][:1] if self.arm == "short" else spec["horizons"]
        self.tau = lags(spec, self.horizons)
        self.extra = {
            "system": self.system,
            "arm": self.arm,
            "options": asdict(self.config),
            "horizons": self.horizons if self.config.weight else [],
            "permutations_sha256": sha(self.permutations) if self.arm == "shuffled" else None,
            "head_seed": seed + 50000,
            "auxiliary_vectors": self.cfg.steps
            * self.cfg.batch
            * len(self.horizons)
            * spec.get("slots", 1)
            if self.config.weight
            else 0,
        }

    def loss(self, model, indices, step):
        net = backbone(model)
        loss = self.train.base(net, indices)
        aux = None
        if isinstance(model, Predictive):
            current, c, future, y = self.train.pair(indices, self.horizons)
            order = (
                expand_shuffle(self.permutations[step - 1], len(current[0]))
                if self.arm == "shuffled"
                else None
            )
            aux = model.loss(
                current,
                self.tau,
                future,
                context=c,
                observations=y if self.arm == "observable" else None,
                shuffle=order,
            )
        self.trace = None
        if step == 1 or step % 10 == 0:
            self.trace = {
                "step": step,
                **gradients(loss, aux, self.interface.view(net), self.config.weight),
            }
        total = loss if aux is None else loss + self.config.weight * aux
        if not torch.isfinite(total):
            raise FloatingPointError("nonfinite JEPA fit")
        return total, sum(self.supervised[i] for i in indices)

    def project(self, model):
        if isinstance(model, Predictive):
            model.update_target()

    def validate(self, model):
        return {"loss": self.validation.base(backbone(model), slice(None)).item()}


class PairedAdapter(Adapter):
    def factory(self):
        model = super().factory()
        self.metadata["backbone_start"] = digest_weights(backbone(model))
        if isinstance(model, Predictive):
            self.metadata["predictor_start"] = digest_weights(model.predictor)
            self.metadata["target_parameters"] = (
                sum(p.numel() for p in model.target.parameters())
                if model.target is not None
                else 0
            )
        return model

    def after_update(self, model):
        if self.work.trace is not None:
            self.log.setdefault("objective_gradients", []).append(self.work.trace)
        super().after_update(model)

    def audit(self, log):
        record = super().audit(log)
        model = self.factory()
        model.load_state_dict(load(self.path / "last.pt")["model"])
        trace = log["objective_gradients"]
        if [t["step"] for t in trace] != [1, *range(10, self.cfg.steps + 1, 10)]:
            raise ValueError("incomplete gradient history")
        record.update(backbone_final=digest_weights(backbone(model)), objective_gradients=trace)
        return record


class Factory:
    """Contract consumed by the existing composition checkpoint reader and sealer."""

    def __init__(self, interface):
        self.interface = interface

    def build(self, plan, name):
        system = name.split("-")[0]
        spec = plan["systems"][system]
        dtype = getattr(torch, plan["training"]["precision"])
        net = self.interface.build(system, spec).to(dtype=dtype)
        return attach(
            net,
            self.interface.view,
            options(plan, name),
            dim=spec["dimension"],
            context=spec.get("context", 0),
            observed=spec["observed"],
            seed=torch.initial_seed() + 50000,
        )

    @staticmethod
    def fixed(development):
        return {}

    @staticmethod
    def audit(stage, records, plan):
        for system in plan["systems"]:
            for seed in plan["stages"][stage]["seeds"]:
                block = {
                    r["extra"]["arm"]: r
                    for r in records
                    if r["seed"] == seed and r["extra"]["system"] == system
                }
                if set(block) != set(arms(stage)):
                    raise ValueError("missing experimental arms")
                for key in (
                    "order_sha256",
                    "exposure_sha256",
                    "backbone_start",
                    "labels",
                    "presentations",
                    "rates_sha256",
                ):
                    if len({r[key] for r in block.values()}) != 1:
                        raise ValueError(f"unpaired {key}")
                for key in ("parameters", "predictor_start"):
                    if len({r[key] for a, r in block.items() if a != "base"}) != 1:
                        raise ValueError(f"unmatched {key}")
                if block["base"]["backbone_final"] != block["detached"]["backbone_final"]:
                    raise ValueError("detached predictor changed observable weights")


def arms(stage):
    return ARMS + (PILOT if stage in ("pilot", "smoke") else ())


class Run:
    """Training never loads either evaluation inputs or references."""

    def __init__(self, study: Study, stage: str):
        if stage not in STAGES:
            raise ValueError("unknown fit stage")
        self.study, self.stage = study, stage
        orig = study.plan()
        self.interface = import_module(f".{study.name}", __package__)
        self.adapter = Factory(self.interface)
        self.development = study.data(stage, "development")
        self.banks = study.data(stage, "banks")
        seeds = orig["stages"][stage]["seeds"]
        names = [f"{system}-{a}" for system in orig["systems"] for a in arms(stage)]
        if stage == "confirm":
            selection = read(study.root / "selection.json")
            if (
                selection["config_sha256"] != sha(orig)
                or set(selection["prefixes"]) != set(names)
                or any(v not in orig["head"]["weights"] for v in selection["weights"].values())
            ):
                raise ValueError("incompatible frozen selection")
        else:
            selection = {
                "weights": {s: orig["head"]["weights"][1] for s in orig["systems"]},
                "prefixes": {k: 2 for k in names} if stage == "smoke" else {},
            }
        self.plan = {**orig, "selection": selection}
        torch.set_num_threads(orig["threads"])
        self.cells = [
            (name, seed)
            for seed in seeds
            for name in random.Random(f"order-{seed}").sample(names, len(names))
        ]
        self.schedule = {
            "stage": stage,
            "version": orig["version"],
            "config_sha256": sha(orig),
            "selection": selection,
            "development_sha256": sha(self.development),
            "banks_sha256": sha(self.banks),
            "cells": [list(c) for c in self.cells],
        }
        self.digest = sha(self.schedule)
        self.datasets = {
            system: tuple(
                self.interface.Data(
                    system,
                    spec,
                    self.development[spec["input"]][role],
                    orig.get("clock", {}).get("dt"),
                )
                for role in ("train", "validation")
            )
            for system, spec in orig["systems"].items()
        }

    def model(self, name, cfg):
        return self.adapter.build(self.plan, name)

    def task(self, root, name, seed):
        if (name, seed) not in self.cells:
            raise ValueError("unregistered fit")
        return PairedAdapter(root / f"{name}-{seed}", self, name, seed, Work(self, name, seed))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seal", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--exercise-restart", action="store_true")
    args = parser.parse_args()
    run = Run(Study(args.study), args.stage)
    if args.seal:
        if args.resume or args.exercise_restart:
            parser.error("sealing does not update the training run")
        print(seal(run, args.directory, args.seal))
    else:
        sweep(run, args.directory, resume=args.resume, interrupt=args.exercise_restart)
