"""Unmarked LOGOS tree reader. The auxiliary target has an entirely separate padding axis."""

import torch
from torch import nn

from ..composition.algebra_tasks import _read_loss
from ..composition.expressions import Op
from ..composition.readers import TreeReader, encode, tree_nodes, tree_summary
from ..generalization.followup import pad


def build(system, spec):
    if system not in ("strict", "bridge") or spec["dimension"] % 2:
        raise ValueError("unregistered expression task")
    return TreeReader(spec["dimension"] // 2, spec["rounds"])


class Route(nn.Module):
    def __init__(self, reader):
        super().__init__()
        self.embedding = reader.input
        self.mix = reader.mix
        self.norm = reader.norm
        self.rounds = reader.rounds

    def forward(self, kinds, links):
        hidden = tree_nodes(self.embedding, self.mix, self.norm, self.rounds, kinds, links)
        return tree_summary(kinds, hidden)


def view(reader):
    return Route(reader)


def context(tensors):
    return tensors[0], tensors[-1]


def counts(kinds, links):
    """Fixed observation control, six node counts and six oriented role counts."""
    types = torch.arange(1, 1 + len(Op), device=kinds.device)
    nodes = (kinds[..., None] == types).sum(-2)
    return torch.cat((nodes.to(links), links.sum((-1, -2))), -1)


def targets(rows):
    """Only training and offline scoring receive D(F) and vF as trees."""
    prompts = [text for r in rows for text in r["future"]]
    tensors = context(encode(prompts, "tree"))
    future = tuple(t.unflatten(0, (len(rows), 2)) for t in tensors)
    return future, counts(*future)


def switches(rows):
    return {
        k: torch.tensor([[r[k]] for r in rows], dtype=torch.float32)
        for k in ("shift", "product")
    }


class Data:
    def __init__(self, system, spec, section, h):
        self.inputs = encode([r["prompt"] for r in section], "tree")
        self.output = pad([torch.tensor(r["tags"]) for r in section], -100)
        self.labels = (self.output != -100).sum(1).tolist()
        self.bits = switches(section)
        self.future, self.fixed = targets(section)

    def base(self, net, idx):
        logits = net(*(t[idx] for t in self.inputs))
        return _read_loss(logits, self.output[idx])

    def pair(self, idx, horizons):
        slots = [i - 1 for i in horizons]
        now = tuple(t[idx] for t in context(self.inputs))
        future = tuple(t[idx][:, slots] for t in self.future)
        return now, None, future, self.fixed[idx][:, slots]
