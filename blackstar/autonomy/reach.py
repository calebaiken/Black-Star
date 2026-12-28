"""Locality intervention. Both learned families see kinds and adjacency only."""

import torch
from torch import nn
from torch.nn import functional as F

from ..composition.expressions import Op
from ..mechanics import smooth_mlp
from . import pointers, programs
from .design import matched


class Upward(nn.Module):
    """Synchronous scalar messages from children. No exact dependency bit is provided.

    One learned logit per node supplies incoming edge predictions. The expansion
    and rule heads see local kinds and the sum of child messages from the previous
    round. No embedding of depth, address, literal, answer or variable name.
    """

    def __init__(self, rounds, width=54):
        super().__init__()
        if type(rounds) is not int or not 1 <= rounds <= 14:
            raise ValueError("invalid message radius")
        self.rounds = rounds
        self.variant = "upward"
        count = 1 + len(Op)
        self.dependency = smooth_mlp(count + 1, 1, width)
        self.decisions = smooth_mlp(2 * count + 1, 6, width)

    def forward(self, kinds, links, slots):
        local = F.one_hot(kinds, num_classes=1 + len(Op)).to(self.dependency[0].weight)
        adjacency = links[:, :3].sum(1).to(local)
        child_kinds = adjacency @ local
        incoming = local.new_zeros((*kinds.shape, 1))
        for _ in range(self.rounds):
            logits = self.dependency(torch.cat([local, incoming], -1))
            incoming = adjacency @ logits.sigmoid()
        flags = self.dependency(torch.cat([local, incoming], -1)).squeeze(-1)
        decision = self.decisions(torch.cat([local, child_kinds, incoming], -1))
        index = torch.arange(len(local), device=local.device)[:, None]
        parent, left, right = slots.unbind(-1)
        return torch.cat(
            [
                decision[index, parent],
                flags.gather(1, left).unsqueeze(-1),
                flags.gather(1, right).unsqueeze(-1),
            ],
            -1,
        )


def names(plan, stage):
    return list(plan["rounds"])


def build(plan, name):
    rounds = plan["rounds"][name]
    if name.startswith("pointer"):
        return pointers.Selector("pointer", plan["tree_width"], rounds)
    if name.startswith("upward"):
        return Upward(rounds, plan["upward_width"])
    raise ValueError("unknown locality intervention")


def fixed(development):
    return {
        "exact": "structural oracle",
        "consistent": "conjoin predicted child flags on +, -, *",
    }


def task(plan, stage, name, seed, dev, banks, prefixes):
    work = programs.ProgramTask(plan, stage, "pointer", seed, dev, banks, prefixes)
    work.extra.update(architecture=name, message_radius=plan["rounds"][name])
    return work


def audit(stage, records, plan):
    matched(
        records,
        names(plan, stage),
        ["settings", "order_sha256", "exposure_sha256", "labels", "presentations"],
    )
    for prefix in ("pointer", "upward"):
        matched(records, [prefix + "6", prefix + "10"], ["initial_sha256", "parameters"])
    if any(r["extra"]["joint_presentations"] for r in records):
        raise ValueError("unexpected composition exposure")
