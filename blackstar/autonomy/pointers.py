"""LOGOS multi-address predictors. Context consists solely of the anonymized input graph."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..composition.readers import TreeReader, encode, tree_nodes, tree_summary
from ..generalization.followup import pad
from .calculus import operators, request, structural


def features(inputs, *, oracle=False):
    """B padded trees, six adjacency channels, and ALL binary slots [B,M,3]."""
    expressions = [request(r["text"], r["domain"]).expression for r in inputs]
    prompts = ["diff " + expr.render() for expr in expressions]
    kinds, _, _, links = encode(prompts, "tree")
    slots = pad(
        [
            torch.tensor([[i, a, b] for i, a, b, _ in operators(e)], dtype=torch.long).reshape(
                -1, 3
            )
            for e in expressions
        ],
        0,
    )
    if oracle:
        marks = torch.zeros_like(kinds)
        for i, expr in enumerate(expressions):
            for (j, _, _, _), step in zip(operators(expr), structural(expr), strict=True):
                marks[i, j] = step[0]
        return kinds, links, slots, marks
    return kinds, links, slots


class Selector(nn.Module):
    """A set of independent address logits can point to multiple nodes in a single tree."""

    def __init__(self, variant, width=32, rounds=6):
        super().__init__()
        if (
            variant not in ("global", "pointer", "attention", "iterative", "oracle")
            or rounds % 2
            or rounds < 2
        ):
            raise ValueError("unknown selector or invalid round count")
        self.variant, self.rounds = variant, rounds
        inherited = TreeReader(width, rounds)
        self.input, self.mix, self.norm = inherited.input, inherited.mix, inherited.norm
        self.outputs = nn.Linear(width, 7)  # expand, 5 rules, incoming derivative edge
        if variant == "oracle":
            self.marker = nn.Parameter(torch.randn(width))
        elif variant == "global":
            self.pool = nn.Linear(2 * width, width)
        elif variant == "attention":
            self.qkv = nn.Linear(width, 3 * width, bias=False)
        elif variant == "iterative":
            self.feedback = nn.Linear(7, width)
            self.pool = nn.Linear(2 * width, width)

    def forward(self, kinds, links, slots, marks=None):
        if (marks is not None) != (self.variant == "oracle"):
            raise ValueError("only the oracle control may receive address markers")
        n = self.rounds // 2 if self.variant == "iterative" else self.rounds

        def embed(ids):
            initial = self.input(ids)
            if marks is not None:
                initial = initial + self.marker * marks.unsqueeze(-1)
            return initial

        hidden = tree_nodes(embed, self.mix, self.norm, n, kinds, links)
        if self.variant == "global":
            # The inherited route input is identical for every address. Raw node kind
            # permits type-specific answers, but same-type occurrences remain aliased.
            global_state = self.pool(tree_summary(kinds, hidden))
            hidden = (self.input(kinds) + global_state[:, None]).tanh()
        elif self.variant == "attention":
            q, k, v = self.qkv(hidden).chunk(3, -1)
            weights = (q @ k.transpose(1, 2)) / math.sqrt(q.shape[-1])
            weights = weights.masked_fill((kinds == 0)[:, None], -torch.inf).softmax(-1)
            hidden = self.norm(hidden + weights @ v)
        elif self.variant == "iterative":
            # Reinject tentative local decisions and the global route summary.
            # No teacher forcing, external state or oracle location.
            tentative = self.feedback(self.outputs(hidden).tanh())
            pooled = self.pool(tree_summary(kinds, hidden))[:, None]
            start = self.norm(hidden + tentative + pooled)
            hidden = tree_nodes(lambda _: start, self.mix, self.norm, n, kinds, links)
        raw = self.outputs(hidden)
        rows = torch.arange(kinds.shape[0], device=kinds.device)[:, None]
        center, left, right = slots.unbind(-1)
        return torch.cat(
            [
                raw[rows, center, :6],
                raw[rows, left, 6:],
                raw[rows, right, 6:],
            ],
            -1,
        )


def choices(logits):
    return torch.cat(
        [
            (logits[..., 0:1] > 0).long(),
            logits[..., 1:6].argmax(-1, keepdim=True),
            (logits[..., 6:] > 0).long(),
        ],
        -1,
    )


def objective(logits, labels):
    """Equal weight for expansion, operation and mean two-edge BCE at valid sites."""
    valid = labels[..., 0] != -100
    z, y = logits[valid], labels[valid]
    select = F.binary_cross_entropy_with_logits(z[:, 0], y[:, 0].to(z))
    op = F.cross_entropy(z[:, 1:6], y[:, 1])
    bind = F.binary_cross_entropy_with_logits(z[:, 6:], y[:, 2:].to(z))
    return (select + op + bind) / 3


def accuracy(logits, labels):
    return ((choices(logits) == labels) | (labels == -100)).flatten(1).all(1)


@torch.no_grad()
def predict(model, inputs):
    oracle = model.variant == "oracle"
    data = features(inputs, oracle=oracle)
    decisions = choices(model(*data))
    if oracle:
        decisions[..., 0] = data[3].gather(1, data[2][..., 0])
    mask = data[2][..., 0].ne(0)
    return [d[m].tolist() for d, m in zip(decisions, mask, strict=True)]
