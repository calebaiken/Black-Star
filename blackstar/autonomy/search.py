"""Only development problems expose truncated syntactic distances and optimal actions."""

import torch
from torch.nn.utils.rnn import pad_sequence

from .design import matched, settings
from .rewrites import Goal, proposals
from .routing import METHODS, Policy, inputs


def names(plan, stage):
    return ["rank", "value"]


def build(plan, name):
    return Policy(name, plan["width"])


def fixed(development):
    return {"methods": list(METHODS), "grammar": "axiom-goal-1"}


def _data(rows, kind):
    x, y = [], []
    for row in rows:
        problem = Goal.read(row["source"], row["target"], row["assumption"])
        choices = proposals(problem.start)
        if len(choices) != len(row["costs"]):
            raise ValueError("candidate order changed")
        x.append(inputs(problem.start, problem.target, choices, kind))
        y.append(torch.tensor(row["costs"], dtype=torch.float32))
    return pad_sequence(x, batch_first=True), pad_sequence(
        y, batch_first=True, padding_value=-1
    )


def objective(model, x, y):
    pred = model(x)
    mask = y >= 0
    optimum = y.masked_fill(~mask, torch.inf).amin(1, keepdim=True)
    target = y.eq(optimum)
    scores = pred if model.kind == "rank" else -pred
    scores = scores.masked_fill(~mask, -torch.inf)
    if model.kind == "rank":
        log_prob = scores.log_softmax(1)
        losses = -(log_prob.masked_fill(~target, 0).sum(1) / target.sum(1))
    else:
        losses = ((pred - y).square() * mask).sum(1) / mask.sum(1)
    hit = target.gather(1, scores.argmax(1, keepdim=True)).float().mean()
    return losses.mean(), hit


class SearchTask:
    def __init__(self, plan, stage, name, seed, dev, banks, prefixes):
        self.cfg = settings(plan, stage, seed)
        self.milestones = {"last": self.cfg.steps}
        self.bank = banks
        self.x, self.y = _data(dev["train"], name)
        self.valid = _data(dev["validation"], name)
        self.supervised = self.y.ge(0).sum(1).tolist()
        self.extra = {
            "features": self.x.size(-1),
            "labels": "one action mask or distance per legal successor",
        }

    def loss(self, model, indices, step):
        loss, _ = objective(model, self.x[indices], self.y[indices])
        return loss, sum(self.supervised[i] for i in indices)

    def validate(self, model):
        loss, hit = objective(model, *self.valid)
        return {"loss": float(loss), "optimal_first": float(hit)}


task = SearchTask


def audit(stage, records, plan):
    matched(
        records,
        names(plan, stage),
        ["labels", "presentations", "settings", "order_sha256", "exposure_sha256"],
    )
