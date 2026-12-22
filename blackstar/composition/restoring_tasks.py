"""Matched graph heads. Separate positivity from a supplied offset and test-time clipping."""

import math
import statistics

import torch
from torch.nn import functional as F

from ..generalization.partition import sha
from .interactions import Interaction, _context
from .physics_tasks import PhysicsTask

METHODS = ("graph_message", "graph_signed", "graph_offset", "graph_positive")
OFFSET = 0.6
FLOOR = 0.01


def positive(u):
    """Positive and tangent to OFFSET + u at u=0 in real arithmetic."""
    intercept = math.log(math.expm1(OFFSET - FLOOR))
    slope = 1 / (-math.expm1(FLOOR - OFFSET))
    return FLOOR + F.softplus(intercept + slope * u)


class Central(Interaction):
    def __init__(self, kind):
        if kind not in ("signed", "clipped", "offset", "positive"):
            raise ValueError("unknown radial transformation")
        super().__init__("symmetric")
        self.kind = kind

    def pairs(self, q, edges, alpha):
        a = _context(q, edges, alpha)
        delta, _, raw = self._messages(q, a, alpha)
        weights = (raw + raw.transpose(1, 2)) / 2
        if self.kind == "offset":
            weights = weights + OFFSET * a.unsqueeze(-1)
        elif self.kind == "positive":
            w = a.unsqueeze(-1)
            u = weights / torch.where(w > 0, w, torch.ones_like(w))
            weights = w * positive(u)
        elif self.kind == "clipped":
            weights = weights.clamp_min(0)
        return delta, weights

    def forward(self, q, edges, alpha):
        delta, weights = self.pairs(q, edges, alpha)
        return (delta * weights).sum(2)


def names(plan):
    if tuple(plan["methods"]) != METHODS:
        raise ValueError("unexpected graph grid")
    return METHODS


def build(plan, name):
    if name not in names(plan):
        raise ValueError("unknown trained arm")
    return Interaction("message") if name == "graph_message" else Central(name.split("_")[1])


def fixed(development):
    return {"graph_clipped": "reuse signed checkpoints without a second fit"}


def budget(plan, records):
    times = {
        k: statistics.median(r["snapshot_cpu_s"]["last"] for r in records if r["name"] == k)
        for k in METHODS
    }
    least = min(times.values())
    n = plan["training"]["steps"]
    return {
        "config_sha256": sha(plan),
        "median_update_cpu_s": times,
        "target_s": least,
        "prefixes": {k: max(1, min(n, round(n * least / t))) for k, t in times.items()},
    }


def task(plan, *args):
    # Supply the shared dynamics adapter's clock fields. No clock data are generated or used.
    return PhysicsTask({**plan, "clock": {"dt": plan["network"]["dt"], "targets": []}}, *args)


def audit(stage, fits, plan):
    for i in plan["stages"][stage]["seeds"]:
        rows = [r for r in fits if r["seed"] == i]
        if len({r["initial_sha256"] for r in rows if r["name"] != "graph_message"}) != 1:
            raise ValueError("unpaired central heads")
        for key in ("parameters", "labels", "order_sha256", "exposure_sha256", "rates_sha256"):
            if len({r[key] for r in rows}) != 1:
                raise ValueError(f"different {key}")
        if rows[0]["parameters"] != 1010 or any(
            r["extra"]["force_calls_per_start"] != 1 for r in rows
        ):
            raise ValueError("different graph resources")
