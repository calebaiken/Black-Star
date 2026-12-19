"""Fit source tags and two stand-alone numerical primitives, never joint derivative answers."""

import random

import torch
from torch import nn
from torch.nn import functional as F

from ..generalization.arithmetic import ArithmeticUnits
from ..generalization.followup import Reader, pad, tagged_operands
from ..generalization.partition import sha
from .schedule import log_visit, occurrences

READERS = ("reader", "reader_varied")
OPERATIONS = ("units", "mlp")


def stream(size, cfg, label):
    # Orders are paired across architectures. The two operator training sets are distinct.
    if size % cfg.batch:
        raise ValueError("uneven minibatches")
    rng = random.Random(f"{label}/{cfg.seed}")
    plan = []
    while len(plan) < cfg.steps:
        ids = rng.sample(range(size), size)
        plan.extend(tuple(ids[i : i + cfg.batch]) for i in range(0, size, cfg.batch))
    return plan[: cfg.steps]


class TagTask:
    def __init__(self, rows, metadata, cfg):
        if any(r.split not in ("train", "validation") for r in rows):
            raise ValueError("reader may only see development rows")
        self.metadata = metadata
        self.plan = stream(160, cfg, "reader")
        metadata["ordered_sha256"] = sha(self.plan)
        varied = metadata["method"] == "reader_varied"

        def encode(split, n):
            items = [r for r in rows if r.family == "power" and r.split == split]
            if split == "train" and len(items) != 160:
                raise ValueError("reader cohort changed")
            x, y = zip(
                *(
                    tagged_operands(*map(str, r.problem.params), view)
                    for r in items
                    for view in range(n)
                )
            )
            return pad(x), pad(y, -100)

        variants = 6 if varied else 1  # three orders, x and t. No y or z.
        self.x, self.y = encode("train", variants)
        self.vx, self.vy = encode("validation", 1)
        self.selection = [
            [i * variants + (visit + i) % variants for i, visit in group]
            for group in occurrences(self.plan)
        ]
        if self.x.shape[1] > 64:
            raise ValueError("reader context exceeded")

    def sample(self, step, cfg, log):
        log_visit(log, self.plan[step - 1])
        return self.selection[step - 1]

    def loss(self, model, indices):
        labels = self.y[indices]
        return (
            F.cross_entropy(model(self.x[indices]).transpose(1, 2), labels),
            int((labels != -100).sum()),
        )

    def validate(self, model):
        logits = model(self.vx)
        ok = (logits.argmax(-1) == self.vy) | (self.vy == -100)
        return {
            "loss": F.cross_entropy(logits.transpose(1, 2), self.vy).item(),
            "all_tags": ok.all(1).float().mean().item(),
        }


def primitives(seed, kind, validation=False):
    """One task learns u*v, another v-1. No calls to any calculus data path."""
    if kind not in ("product", "decrement"):
        raise ValueError("unknown operator")
    rng = random.Random(f"primitive/{seed}/{kind}/{validation}")
    rows = []
    for magnitude in range(33, 41) if validation else range(1, 33):
        for sign in (1, -1):
            for v in range(2, 7):
                u = sign * magnitude
                z = rng.choice((-3, 0, 3))
                label = u * v if kind == "product" else v - 1
                rows.append(([u, v, z, 1], label))
    rng.shuffle(rows)
    return rows


class SeparateMLP(nn.Module):
    """No shared parameters or features other than the supplied operand vector."""

    def __init__(self):
        super().__init__()
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 1)) for _ in range(2)
        )
        self.register_buffer("inputs", torch.tensor([32.0, 6.0, 3.0, 1.0]))
        self.register_buffer("outputs", torch.tensor([192.0, 5.0]))

    def forward(self, x):
        return torch.cat([head(x / self.inputs) for head in self.heads], -1) * self.outputs


def component(method, config):
    if method in READERS:
        return Reader(False, **config["small"])
    if method == "units":
        return ArithmeticUnits()
    if method == "mlp":
        return SeparateMLP()
    raise ValueError("unsupported component")


class ArithmeticTask:
    """Independent operand streams and disjoint output parameters, one optimizer step."""

    def __init__(self, metadata, cfg, seed):
        self.metadata = metadata
        operators = ("product", "decrement")
        records = [primitives(seed, name) for name in operators]
        valid = [primitives(seed, name, True) for name in operators]
        metadata["primitive_sha256"] = sha([records, valid])
        self.plan = list(
            zip(*(stream(len(r), cfg, k) for k, r in zip(operators, records)), strict=True)
        )
        metadata["ordered_sha256"] = sha(self.plan)

        def tensors(items):
            return [
                (torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
                for x, y in (zip(*v) for v in items)
            ]

        self.data, self.valid = tensors(records), tensors(valid)
        self.scale = torch.tensor([192.0, 5.0])

    def sample(self, step, cfg, log):
        self.penalty = 0.005 * min(1.0, max(0.0, 2 * step / cfg.steps - 0.5))
        selection = self.plan[step - 1]
        for head, ids in enumerate(selection):
            log_visit(log, [head * 320 + i for i in ids])
        return selection

    def loss(self, model, indices):
        error = []
        for j, ids in enumerate(indices):
            x, y = self.data[j]
            idx = list(ids)
            error.append((model(x[idx])[:, j] - y[idx]) / self.scale[j])
        loss = torch.stack(error).square().mean()
        if isinstance(model, ArithmeticUnits):
            loss = loss + self.penalty * model.penalty()
        return loss, 0

    def after_update(self, model):
        if isinstance(model, ArithmeticUnits):
            model.project()

    def validate(self, model):
        diff = torch.stack([model(x)[:, j] - y for j, (x, y) in enumerate(self.valid)], 1)
        return {
            "loss": (diff / self.scale).square().mean().item(),
            "product": (diff[:, 0].abs() < 0.5).float().mean().item(),
            "decrement": (diff[:, 1].abs() < 0.5).float().mean().item(),
        }
