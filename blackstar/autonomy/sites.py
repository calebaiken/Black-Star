"""Address interventions on the inherited route reader and a STOP-weighted control."""

import torch
from torch.nn import functional as F

from ..composition.readers import tree_nodes, tree_summary
from . import pointers, programs
from .design import Study, matched
from .reach import Upward


class Sites(Study):
    """Reuse the fixed study runner without changing the original eight-study registry."""

    def __post_init__(self):
        if self.name != "sites":
            raise ValueError("expected the sites follow-up")

    def module(self, suffix=""):
        if suffix == "_data":
            from .sites_data import Generator

            return Generator(self.root.parent)
        return super().module(suffix)


def addresses(kinds, dtype):
    """Walsh signs for [B,N] one-based preorder occurrences. Six channels encode six bits."""
    if kinds.ndim != 2 or not 1 <= kinds.shape[1] <= 64:
        raise ValueError("expected bounded preorder indices including the pad column")
    ordinal = torch.arange(kinds.shape[1], device=kinds.device)
    channel = torch.arange(1, 33, device=kinds.device)
    bits = ordinal[:, None] & channel[None, :]
    parity = bits ^ (bits >> 1)
    parity = parity ^ (parity >> 2)
    parity = parity ^ (parity >> 4)
    return (0.5 - (parity & 1).to(dtype)) * kinds.ne(0).unsqueeze(-1)


class Addressed(pointers.Selector):
    """Weight- and update-matched readouts. No trainable position table."""

    def __init__(self, variant, rounds=6):
        if variant not in ("indexed", "ordered", "context"):
            raise ValueError("unknown occurrence readout")
        super().__init__("global", width=32, rounds=rounds)
        self.variant = variant

    def forward(self, kinds, links, slots):
        local = self.input(kinds)
        code = addresses(kinds, local.dtype)
        start = local if self.variant == "indexed" else local + code
        nodes = tree_nodes(lambda _: start, self.mix, self.norm, self.rounds, kinds, links)
        state = self.pool(tree_summary(kinds, nodes))
        readout = local + state[:, None] + code
        if self.variant == "context":
            readout = readout + nodes
        raw = self.outputs(readout.tanh())
        rows = torch.arange(len(kinds), device=kinds.device)[:, None]
        center, left, right = slots.unbind(-1)
        return torch.cat([raw[rows, center, :6], raw[rows, left, 6:], raw[rows, right, 6:]], -1)


class Weighted(programs.ProgramTask):
    """Reweight only the rule term. Validation still uses the unweighted metric."""

    def loss(self, model, indices, step):
        labels = self.targets[indices]
        logits = model(*(x[indices] for x in self.features))
        valid = labels[..., 0] != -100
        z, y = logits[valid], labels[valid]
        select = F.binary_cross_entropy_with_logits(z[:, 0], y[:, 0].to(z))
        weights = z.new_tensor([self.extra["stop_weight"], 1, 1, 1, 1])
        rule = F.cross_entropy(z[:, 1:6], y[:, 1], weight=weights)
        bind = F.binary_cross_entropy_with_logits(z[:, 6:], y[:, 2:].to(z))
        return (select + rule + bind) / 3, int(labels.ne(-100).sum())


def names(plan, stage):
    return plan["models"]


def build(plan, name):
    if name not in plan["models"] or plan["tree_width"] != 32:
        raise ValueError("invalid site model")
    if name in ("upward", "weighted"):
        return Upward(plan["rounds"], plan["upward_width"])
    if name in ("pointer", "global"):
        return pointers.Selector(name, width=plan["tree_width"], rounds=plan["rounds"])
    return Addressed(name, plan["rounds"])


def fixed(development):
    return {"exact": "typed structure and supplied calculus library"}


def task(plan, stage, name, seed, dev, banks, prefixes):
    cls = Weighted if name == "weighted" else programs.ProgramTask
    work = cls(plan, stage, "pointer", seed, dev, banks, prefixes)
    work.extra.update(
        architecture=name, stop_weight=plan["stop_weight"] if name == "weighted" else 1
    )
    return work


def audit(stage, records, plan):
    fields = ["settings", "order_sha256", "exposure_sha256", "labels", "presentations"]
    matched(records, names(plan, stage), fields)
    for family in (["global", "indexed", "ordered", "context"], ["upward", "weighted"]):
        matched(records, family, ["initial_sha256", "parameters"])
    if any(r["extra"]["joint_presentations"] for r in records):
        raise ValueError("composition leaked into training")
