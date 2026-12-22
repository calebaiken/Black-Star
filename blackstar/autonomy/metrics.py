"""Matched acceleration fits. Squared speed provides a separate scale calibration."""

import torch

from ..composition.physics_data import decode_array
from ..mechanics import smooth_mlp
from .design import matched, settings
from .stereo import FIELDS, PositiveMetric, ambient, local


def names(plan, stage):
    return plan["models"]


def build(plan, name):
    if name in FIELDS:
        return PositiveMetric(name, plan["width"], plan["epsilon"])
    if name in ("chart", "ambient"):
        n = 2 if name == "chart" else 3
        return smooth_mlp(2 * n, n, plan["width"])
    raise ValueError("unknown acceleration model")


def fixed(development):
    return {
        "supplied": "exact Christoffel contraction on a fixed chart, RK4",
        "exact": "round exponential and transported velocity",
        "projected": "project the ambient fit after each RK4 step",
    }


def _pair(row):
    return decode_array(row["inputs"]["initial"]), decode_array(row["acceleration"])


class GeodesicTask:
    def __init__(self, plan, stage, name, seed, dev, bank, prefixes):
        self.cfg = settings(plan, stage, seed)
        self.radius = plan["radius"]
        self.name = name
        self.bank = bank
        self.milestones = {"last": self.cfg.steps}
        self.initial, self.y = _pair(dev["train"])
        self.validation = _pair(dev["validation"])
        self.supervised = [3 + int(name == "calibrated")] * len(self.y)
        self.extra = {
            "labels": "Cartesian acceleration",
            "additional_speed2": name == "calibrated",
        }

    def _loss(self, model, inputs, y):
        x, v = inputs.chunk(2, -1)
        acc, g = ambient(model, self.name, x, v, self.radius)
        result = ((acc - y) / self.radius).square().mean()
        if self.name == "calibrated":
            _, u = local(x, v, self.radius, 1)
            speed = torch.einsum("bi,bij,bj->b", u, g, u)
            result = result + ((speed - v.square().sum(1)) / self.radius**2).square().mean()
        return result

    def loss(self, model, indices, step):
        return self._loss(model, self.initial[indices], self.y[indices]), len(
            indices
        ) * self.supervised[0]

    def validate(self, model):
        return {"loss": float(self._loss(model, *self.validation))}


task = GeodesicTask


def audit(stage, records, plan):
    matched(
        records,
        plan["models"],
        ["settings", "order_sha256", "exposure_sha256", "presentations"],
    )
    matched(records, ["calibrated", "metric"], ["parameters", "initial_sha256"])
