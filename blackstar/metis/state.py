"""Whitelisted, pre-execution inputs only. Feature order is part of the model contract."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
import torch

from ..autonomy.rewrites import Goal
from ..autonomy.routing import _bag, distance
from ..composition.expressions import Op
from . import physics, proofs

FEATURES = {
    "proof": (
        "source_size",
        "target_size",
        "source_depth",
        "target_depth",
        "nodes",
        "calls",
        "mismatch",
        "overlap",
        "source_repeat",
        "target_repeat",
        "quotient",
        "restricted",
        *(f"{side}_{op.name}" for side in ("source", "target") for op in Op),
    ),
    "clock": (
        "count",
        "duration",
        "q0",
        "v0",
        "F0",
        "horizon",
        *(
            f"{name}_{component}"
            for name in ("last", "mean", "sd", "span", "increment", "curvature")
            for component in ("q", "v", "F")
        ),
    ),
}
ACTIONS = {"proof": proofs.ACTIONS, "clock": physics.ACTIONS}
ALL = proofs.ACTIONS + physics.ACTIONS
DIM = 24


@dataclass(frozen=True)
class State:
    domain: str
    features: tuple[float, ...]
    eligible: tuple[str, ...]

    def __post_init__(self):
        if (
            self.domain not in FEATURES
            or len(self.features) != DIM
            or any(not isfinite(v) or abs(v) > 1 for v in self.features)
        ):
            raise ValueError("invalid observable state")
        if (
            not self.eligible
            or len(set(self.eligible)) != len(self.eligible)
            or not set(self.eligible) <= set(ACTIONS[self.domain])
        ):
            raise ValueError("invalid eligible actions")


def observe(
    problem: proofs.Problem | physics.History,
    eligible: tuple[str, ...] | None = None,
    limits=proofs.LIMITS,
) -> State:
    if type(problem) is proofs.Problem:
        domain = "proof"
        g = Goal.read(problem.source, problem.target, problem.assumption)
        a, b = g.start.tree, g.target.tree
        left, right = _bag(a), _bag(b)
        values = [
            a.size / 25,
            b.size / 25,
            a.depth / 14,
            b.depth / 14,
            limits.nodes / 32,
            limits.calls / 32,
            distance(g.start, g.target) / 51,
            sum((left & right).values()) / max(a.size, b.size),
            1 - len(left) / a.size,
            1 - len(right) / b.size,
            g.start.over is not None,
            problem.assumption != "real",
            *(
                sum(count for node, count in bag.items() if node.op == op) / tree.size
                for bag, tree in ((left, a), (right, b))
                for op in Op
            ),
        ]
    elif type(problem) is physics.History:
        domain = "clock"
        h = np.asarray(problem.samples)
        stats = np.stack(
            [
                h[-1],
                h.mean(0),
                h.std(0),
                np.ptp(h, axis=0),
                np.abs(np.diff(h, axis=0)).mean(0),
                np.abs(np.diff(h, n=2, axis=0)).mean(0),
            ]
        )
        values = [
            len(h) / 9,
            (len(h) - 1) * physics.DT / 2,
            *np.tanh(h[0]),
            physics.STEP * physics.HORIZON / 4,
            *np.tanh(stats).flatten(),
        ]
    else:
        raise TypeError("expected a proof request or measured history")
    return State(
        domain, tuple(map(float, values)), ACTIONS[domain] if eligible is None else eligible
    )


def batch(states: list[State]):
    domain = states[0].domain
    if any(s.domain != domain for s in states):
        raise ValueError("batch one domain at a time")
    actions = ACTIONS[domain]
    x = torch.tensor([s.features for s in states], dtype=torch.float32)
    ids = torch.tensor([ALL.index(a) for a in actions])
    valid = torch.tensor([[a in s.eligible for a in actions] for s in states])
    return x, ids, valid


def descriptors(action: str):
    """Public properties of the method implementation, independent of outcomes."""
    base = action.removeprefix("beam_")
    return [
        action.startswith("beam_"),
        base == "breadth",
        base in ("rank", "value", "basis", "direct"),
        base in ("edit", "value", "bag"),
        base in ("compact", "inner", "outer"),
        base in ("sparse", "linear", "ridge", "full", "basis"),
        base in ("ridge", "sparse"),
        base in ("linear", "compact"),
        base in ("edit", "bag"),
        base in ("direct", "rank"),
    ]
