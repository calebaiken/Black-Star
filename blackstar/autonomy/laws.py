"""Fit an operator on independent training queries, conditioned on causal measurements."""

import torch
from torch.nn import functional as F

from ..composition.physics_data import decode_array
from .design import matched, settings
from .fields import Episode, Field


def names(plan, stage):
    return [f"{system}_{kind}" for system, kinds in plan["models"].items() for kind in kinds]


def build(plan, name):
    system, kind = name.split("_")
    return Field(plan, system, kind)


def fixed(development):
    return {
        "sparse": "SVD on the supplied mechanical library",
        "known": "privileged grading control",
    }


def _pair(block, system):
    x = Episode.decode(block["inputs"], system)
    y = decode_array(block["forces"])
    if y.shape != (x.probes.shape[:2] if system == "clock" else x.probes.shape):
        raise ValueError("force label shape mismatch")
    return x, y


class ForceTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        self.cfg = settings(plan, stage, seed)
        self.bank = banks
        system, kind = name.split("_")
        self.milestones = {"last": self.cfg.steps}
        self.train, self.targets = _pair(development[system]["train"], system)
        self.validation = _pair(development[system]["validation"], system)
        self.supervised = [self.targets[0].numel()] * len(self.targets)
        self.extra = {
            "labels": "scalar components of held-apart training probe forces",
            "probes": plan["probes"],
            "initial_only": kind == "initial",
            "system": system,
        }

    def loss(self, model, indices, step):
        target = self.targets[indices]
        return F.mse_loss(model(self.train.subset(indices)), target), target.numel()

    def validate(self, model):
        x, y = self.validation
        return {"loss": float(torch.mean((model(x) - y).square()))}


task = ForceTask


def audit(stage, records, plan):
    for system, kinds in plan["models"].items():
        prefix = system + "_"
        matched(
            records,
            [prefix + k for k in kinds],
            ["labels", "presentations", "settings", "exposure_sha256", "order_sha256"],
        )
        matched(
            records, [prefix + "initial", prefix + "basis"], ["initial_sha256", "parameters"]
        )
