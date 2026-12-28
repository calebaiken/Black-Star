"""Learn one-step ordering from development choices. The search and rule library are fixed."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from ..training import Settings
from .derivations import RULES, at, moves
from .expressions import Op, parse

WIDTH = len(RULES) + 3 * len(Op) + 1 + 3


def features(expr, actions):
    """One input row per action, without digits, symbol names, targets or teacher scores."""
    rows = []
    for action in actions:
        address = action.address
        a, b = at(expr, address).children
        parent = at(expr, address[:-1]).op if address else None
        rows.append(
            [
                *(action.rule == k for k in RULES),
                *(parent == k for k in (None, *Op)),
                *(a.op == k for k in Op),
                *(b.op == k for k in Op),
                len(address) / 14,
                a.size / 16,
                b.size / 16,
            ]
        )
    return torch.tensor(rows, dtype=torch.float32).reshape(len(rows), WIDTH)


class RankNet(nn.Module):
    """Shared scalar score on typed local features [B,actions,channels]."""

    def __init__(self, width=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(WIDTH, width),
            nn.Tanh(),
            nn.Linear(width, width),
            nn.Tanh(),
            nn.Linear(width, 1, bias=False),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def rank(self, expr, actions):
        return self(features(expr, actions)).tolist()


def names(plan):
    return ["policy"]


def build(plan, name):
    if name != "policy":
        raise ValueError("unknown policy")
    return RankNet(plan["policy_width"])


def fixed(development):
    return {"teacher": "compact", "supervision": "one verified choice per source"}


def _data(rows):
    inputs, labels = [], []
    for row in rows:
        x = parse(row["source"])
        options = moves(x)
        j = row["label"]
        if (
            not 0 <= j < len(options)
            or options[j].result.render() != row["teacher"]
            or row["verification"]["outcome"] != "VERIFIED"
        ):
            raise ValueError("teacher alignment changed")
        inputs.append(features(x, options))
        labels.append(j)
    return pad_sequence(inputs, batch_first=True), torch.tensor(labels)


def _loss(model, batch):
    x, label = batch
    padding = x[:, :, : len(RULES)].sum(-1) == 0
    logits = model(x).masked_fill(padding, -torch.inf)
    return F.cross_entropy(logits, label), logits


class PolicyTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        if name != "policy" or prefixes:
            raise ValueError("unexpected policy or budget")
        cfg = plan["training"].copy()
        if stage == "smoke":
            cfg.update(steps=plan["stages"][stage]["steps"], validate_every=2)
        self.cfg = Settings(seed=seed, **cfg)
        self.bank = banks
        self.milestones = {"last": self.cfg.steps}
        self.train = _data(development["train"])
        self.validation = _data(development["validation"])
        self.supervised = [1] * len(development["train"])
        self.extra = {"teacher": "compact", "feature_width": WIDTH, "rules": list(RULES)}

    def loss(self, model, indices, step):
        data = tuple(x[indices] for x in self.train)
        return _loss(model, data)[0], len(indices)

    def validate(self, model):
        loss, scores = _loss(model, self.validation)
        accuracy = (scores.argmax(-1) == self.validation[1]).float().mean()
        return {"loss": loss.item(), "agreement": accuracy.item()}


def task(*args):
    return PolicyTask(*args)


def audit(stage, fits, plan):
    if any(f["labels"] != f["presentations"] or f["name"] != "policy" for f in fits):
        raise ValueError("invalid policy training exposure")
    if len({r["exposure_sha256"] for r in fits}) != 1:
        raise ValueError("unequal passes")
