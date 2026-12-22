"""Verified search with common budgets. Learned policies can rank but cannot mint edges."""

import math
from collections import Counter
from dataclasses import asdict, dataclass

import torch
from torch import nn

from ..composition.derivations import Limits, at
from ..composition.expressions import Op
from ..mechanics import smooth_mlp
from .rewrites import RULES, Term, parse_goal, proposals, record, verify

METHODS = (
    "compact",
    "inner",
    "outer",
    "breadth",
    "edit",
    "beam_edit",
    "rank",
    "value",
    "beam_rank",
    "beam_value",
)


def mismatch(a, b):
    """Ordered tree mismatch, with unit substitution cost and all unmatched descendants."""
    cost = int((a.op, a.value) != (b.op, b.value))
    if not a.children or not b.children:
        return cost + abs(a.size - b.size)
    return cost + sum(mismatch(x, y) for x, y in zip(a.children, b.children, strict=True))


def distance(state, goal):
    return mismatch(state.tree, goal.tree) + int(state.over != goal.over)


def _bag(tree):
    bag = Counter()

    def walk(t):
        bag[t] += 1
        for c in t.children:
            walk(c)

    walk(tree)
    return bag


def _term(state, goal):
    a, b = state.tree, goal.tree
    left, right = _bag(a), _bag(b)
    common = sum((left & right).values())
    return [
        distance(state, goal) / 12,
        int(state == goal),
        int(state.over is not None),
        abs(a.depth - b.depth) / 6,
        a.size / 16,
        b.size / 16,
        (a.size - common) / 8,
        (b.size - common) / 8,
        *(
            abs(
                sum(k for node, k in left.items() if node.op == op)
                - sum(k for node, k in right.items() if node.op == op)
            )
            / 6
            for op in Op
        ),
        *(a.op == op for op in Op),
        *(b.op == op for op in Op),
    ]


def _local(state, action):
    left, right = at(state.tree, action.address).children
    return [
        *(action.rule == r for r in RULES),
        len(action.address) / 8,
        left.size / 12,
        right.size / 12,
        *(left.op == op for op in Op),
        *(right.op == op for op in Op),
    ]


def inputs(state, goal, choices, kind):
    """Value uses only the successor and stated destination. Rank also sees the move."""
    base = _term(state, goal) if kind == "rank" else []
    return torch.tensor(
        [
            [*base, *_term(p.result, goal), *(_local(state, p) if kind == "rank" else [])]
            for p in choices
        ],
        dtype=torch.float32,
    )


class Policy(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        if kind not in ("rank", "value"):
            raise ValueError("unknown search policy")
        self.kind = kind
        size = 8 + 3 * len(Op)
        extra = len(RULES) + 3 + 2 * len(Op)
        self.net = smooth_mlp(size if kind == "value" else 2 * size + extra, 1, width)

    def forward(self, x):
        return self.net(x).squeeze(-1)


@torch.no_grad()
def _prices(state, goal, actions, method, model):
    key = method.removeprefix("beam_")
    if key in ("rank", "value"):
        costs = model(inputs(state, goal, actions, key))
        if not costs.isfinite().all():
            raise ValueError("invalid policy scores")
        sign = 1 if key == "value" else -1
        return [(sign * c,) for c in costs.tolist()]
    if key == "edit":
        return [(distance(a.result, goal),) for a in actions]
    if key == "compact":
        return [(a.result.tree.size, -len(a.address)) for a in actions]
    if key in ("inner", "outer"):
        s = 1 if key == "outer" else -1
        return [(s * len(a.address),) for a in actions]
    return [(0,)] * len(actions)


@dataclass(frozen=True)
class State:
    term: Term
    path: tuple[int, ...]


DEFAULT = Limits(12, 16)


def solve(source, target, assumption, method, limits=DEFAULT, model=None):
    """Layered search. Count an expansion before ordering, a call before accepting."""
    if method not in METHODS or not isinstance(limits, Limits):
        raise ValueError("unknown method or limits")
    name = method.removeprefix("beam_")
    if (name in ("rank", "value")) != (model is not None) or (
        model is not None and model.kind != name
    ):
        raise ValueError("incompatible search policy")
    goal, refusal = parse_goal(source, target, assumption)
    if refusal is not None:
        return refusal
    width = 2 if method.startswith("beam_") else math.inf if method == "breadth" else 1
    seen = {goal.start}
    frontier = [State(goal.start, ())]
    attempts = []
    nodes = candidates = 0

    def finish(reason, path=()):
        return {
            "context": asdict(goal.context),
            "method": method,
            "limits": asdict(limits),
            "outcome": "VERIFIED" if path else "INCONCLUSIVE",
            "reason": reason,
            "path": list(path),
            "nodes": nodes,
            "calls": len(attempts),
            "candidates": candidates,
            "attempts": attempts,
            "obligations": [] if path else ["reach requested ordered form"],
        }

    if goal.start == goal.target:
        return {**finish("zero-step identity"), "outcome": "UNCHANGED", "obligations": []}
    while frontier:
        layer = []
        for state in frontier:
            if nodes >= limits.nodes:
                break
            nodes += 1
            options = [p for p in proposals(state.term) if p.result not in seen]
            candidates += len(options)
            if options:
                costs = _prices(state.term, goal.target, options, method, model)
                layer.extend((c, state, p) for p, c in zip(options, costs, strict=True))
        next_frontier = []
        for _, s, p in sorted(layer, key=lambda item: item[0]):
            if len(next_frontier) >= width:
                break
            if p.result in seen:
                continue
            if len(attempts) >= limits.calls:
                return finish("verification budget")
            checked = verify(s.term, p, goal.context)
            attempts.append(record(checked))
            if checked.accepted:
                seen.add(p.result)
                path = (*s.path, len(attempts) - 1)
                if p.result == goal.target:
                    return finish("target reached", path)
                next_frontier.append(State(p.result, path))
        if nodes >= limits.nodes:
            return finish("node budget")
        if len(attempts) >= limits.calls:
            return finish("verification budget")
        frontier = next_frontier
    return finish("no further legal move")
