"""Inference over the whole AXIOM tree. One evaluation per scalar message.

These graphs carry the same kinds and six edge channels as the token-aligned
reader. They do not need the token offsets or its shorter prompt limit.
"""

from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import one_hot

from ..composition.expressions import Expr, Op
from .calculus import request
from .pointers import choices
from .reach import Upward


@dataclass(frozen=True)
class Forest:
    kinds: Tensor  # [B,N], preorder. Column zero is a sentinel, as in TreeReader.
    levels: Tensor  # [B,N], leaves are level one
    children: Tensor  # [B,N,2], zero for a leaf
    slots: Tensor  # [B,M,3], padded (parent, left, right) operator indices

    def dense(self):
        """Compile both parent-to-child and child-to-parent edges for the original readers."""
        batch, size = self.kinds.shape
        links = torch.zeros(batch, 6, size, size)
        rows, parents = self.children[..., 0].nonzero(as_tuple=True)
        kind = self.kinds[rows, parents]
        symmetric = (kind == _TYPE[Op.ADD]) | (kind == _TYPE[Op.MUL])
        for side in range(2):
            child = self.children[rows, parents, side]
            channel = (~symmetric).long() * (side + 1)
            links[rows, channel, parents, child] = 1
            links[rows, channel + 3, child, parents] = 1
        return self.kinds, links, self.slots


_TYPE = {kind: i for i, kind in enumerate(Op, 1)}


def compile_trees(expressions: list[Expr]) -> Forest:
    """CPU compiler on typed occurrences. Never inspect a label or choose an address."""
    if not 1 <= len(expressions) <= 64 or any(type(t) is not Expr for t in expressions):
        raise ValueError("expected 1..64 bounded AXIOM expressions")
    width = max(t.size for t in expressions)
    kinds, levels, children, slots = [], [], [], []

    def visit(t, ordinal):
        yield (
            _TYPE[t.op],
            t.depth,
            (ordinal + 1, ordinal + 1 + t.children[0].size) if t.children else (0, 0),
        )
        if t.children:
            yield from visit(t.children[0], ordinal + 1)
            yield from visit(t.children[1], ordinal + 1 + t.children[0].size)

    zero = (0, 0, (0, 0))
    for tree in expressions:
        nodes = [zero, *visit(tree, 1)] + [zero] * (width - tree.size)
        k, h, c = zip(*nodes, strict=True)
        sites = [(i, a, b) for i, (a, b) in enumerate(c) if a]
        slots.append(sites + [(0, 0, 0)] * (width // 2 - len(sites)))
        kinds.append(k)
        levels.append(h)
        children.append(c)
    return Forest(
        torch.tensor(kinds),
        torch.tensor(levels),
        torch.tensor(children),
        torch.tensor(slots, dtype=torch.long).view(len(expressions), width // 2, 3),
    )


@torch.no_grad()
def bottom_up(model: Upward, forest: Forest):
    """Evaluate stabilized logits [B,M,8] using only the trained maps and syntax.

    A node uses its own kind, unordered child kind counts and the sum of the
    final scalar messages from its two children. Only bindings retain order.
    """
    if not isinstance(model, Upward):
        raise TypeError("need the child-only scalar recurrence")
    x = one_hot(forest.kinds, len(Op) + 1).to(model.dependency[0].weight)
    messages = x.new_zeros(forest.kinds.shape)
    bits = torch.zeros_like(messages)
    incoming = torch.zeros_like(messages)
    for level in range(1, int(forest.levels.max()) + 1):
        rows, indices = (forest.levels == level).nonzero(as_tuple=True)
        u, v = forest.children[rows, indices].unbind(-1)
        total = messages[rows, u] + messages[rows, v]
        logit = model.dependency(torch.cat([x[rows, indices], total[:, None]], -1)).squeeze(-1)
        bits[rows, indices] = logit
        messages[rows, indices] = logit.sigmoid()
        incoming[rows, indices] = total

    # Compact away padding so each internal occurrence uses one decision call.
    output = x.new_zeros((*forest.slots.shape[:2], 8))
    rows, indices = forest.slots[..., 0].nonzero(as_tuple=True)
    p, u, v = forest.slots[rows, indices].unbind(-1)
    features = torch.cat([x[rows, p], x[rows, u] + x[rows, v], incoming[rows, p, None]], -1)
    output[rows, indices, :6] = model.decisions(features)
    output[rows, indices, 6] = bits[rows, u]
    output[rows, indices, 7] = bits[rows, v]
    return output


@torch.no_grad()
def predict(model, inputs, *, scheduled=False):
    """Return native decisions in operator preorder, including redundant instructions."""
    forest = compile_trees([request(**v).expression for v in inputs])
    logits = bottom_up(model, forest) if scheduled else model(*forest.dense())
    if not torch.isfinite(logits).all():
        raise ArithmeticError("nonfinite learned decision")
    valid = forest.slots[..., 0].ne(0)
    return [d[m].tolist() for d, m in zip(choices(logits), valid, strict=True)]
