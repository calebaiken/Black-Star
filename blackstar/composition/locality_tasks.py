"""Intervene on the shift readout only. All heads share the original tree encoder."""

import torch
from torch.nn import functional as F

from ..generalization.followup import pad
from ..nano import T
from ..training import Settings
from .expressions import Op, parse
from .readers import TreeReader, encode, source

VARIANTS = ("global", "focus", "subtree")


def _power(text):
    def find(node):
        if node.op is Op.POWER:
            yield node
        for child in node.children:
            yield from find(child)

    (power,) = find(parse(source(text)))
    return "diff " + power.render()


def _focus(graph):
    """Relabel the unique power as readout node 1, preserving every signed edge and span."""
    kinds, span, end, links = graph
    mask = kinds == (1 + list(Op).index(Op.POWER))
    if not (mask.sum(1) == 1).all():
        raise ValueError("exactly one power required")
    i = mask.long().argmax(1)
    b, n = kinds.shape
    perm = torch.arange(n).repeat(b, 1)
    perm[:, 1] = i
    perm[torch.arange(b), i] = 1
    links = links.gather(2, perm[:, None, :, None].expand_as(links))
    links = links.gather(3, perm[:, None, None, :].expand_as(links))
    return kinds.gather(1, perm), perm.gather(1, span), end, links


def inputs(prompts, method):
    graph = encode(prompts, "tree")
    if method == "global":
        return graph
    if method == "focus":
        return graph + _focus(graph)
    if method == "subtree":
        return graph + encode([_power(text) for text in prompts], "tree")
    raise ValueError("unknown view")


class LocalReader(TreeReader):
    def forward(self, *tensors):
        full = super().forward(*tensors[:4])
        if len(tensors) == 4:
            return full
        # Replace only the BOS decision. The source roles and product flag always see context.
        shift = super().forward(*tensors[4:])[:, :1]
        return torch.cat((shift, full[:, 1:]), 1)


def names(plan):
    if tuple(plan["methods"]) != VARIANTS:
        raise ValueError("unexpected location study")
    return VARIANTS


def build(plan, name):
    if name not in names(plan):
        raise ValueError("unknown model")
    return LocalReader()


def fixed(development):
    return {}


def _data(rows, method):
    return inputs([r["prompt"] for r in rows], method), pad(
        [torch.tensor(r["tags"]) for r in rows], -100
    )


class LocalTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        options = plan["training"].copy()
        if stage == "smoke":
            options.update(steps=plan["stages"][stage]["steps"], validate_every=2)
        self.cfg = Settings(seed=seed, **options)
        self.milestones = {"last": self.cfg.steps}
        self.bank = banks
        self.train, self.labels = _data(development["train"], name)
        self.validation = _data(development["validation"], name)
        self.supervised = (self.labels != -100).sum(1).tolist()
        self.extra = {"tokenizer": T.VERSION, "passes_per_example": len(self.train) // 4}

    def loss(self, model, indices, step):
        logits = model(*(x[indices] for x in self.train))
        labels = self.labels[indices]
        return F.cross_entropy(logits.transpose(1, 2), labels), int((labels != -100).sum())

    def validate(self, model):
        x, y = self.validation
        logits = model(*x)
        ok = (logits.argmax(-1) == y) | (y == -100)
        return {
            "loss": F.cross_entropy(logits.transpose(1, 2), y).item(),
            "tags": ok.all(1).float().mean().item(),
        }


def task(*args):
    return LocalTask(*args)


def audit(stage, fits, plan):
    for seed in plan["stages"][stage]["seeds"]:
        arm = [f for f in fits if f["seed"] == seed]
        for key in (
            "parameters",
            "initial_sha256",
            "labels",
            "order_sha256",
            "rates_sha256",
            "exposure_sha256",
        ):
            if len({r[key] for r in arm}) != 1:
                raise ValueError(f"unmatched {key}")
