"""Learned operation probes. No product or decrement is in the input vector."""

from fractions import Fraction

import torch
from torch import nn

from .interfaces import emit

METHODS = ("mlp", "nalu", "nmu")


def features(fields):
    return [float(fields.coefficient), float(fields.degree), float(fields.offset), 1.0]


def examples(rows):
    if any(r.split not in ("train", "validation") for r in rows):
        raise ValueError("operation labels restricted to development")
    x = torch.tensor(
        [[int(r.coefficient), int(r.degree), int(r.offset), 1] for r in rows],
        dtype=torch.float64,
    )
    a, n, _, _ = x.unbind(-1)
    return x, torch.stack([a * n, n - 1], -1)


class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 2)
        )
        self.register_buffer("inputs", torch.tensor([90.0, 12.0, 10.0, 1.0]))
        self.register_buffer("outputs", torch.tensor([1000.0, 12.0]))

    def forward(self, x):
        return self.net(x / self.inputs) * self.outputs


class NALU(nn.Module):
    """Tied accumulator weights and a learned gate for each scalar output."""

    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.empty(4, 2))
        self.m = nn.Parameter(torch.empty(4, 2))
        self.g = nn.Parameter(torch.empty(4, 2))
        nn.init.xavier_uniform_(self.w)
        nn.init.xavier_uniform_(self.m)
        nn.init.uniform_(self.g, -0.01, 0.01)

    def forward(self, x):
        w = self.w.tanh() * self.m.sigmoid()
        gate = (x @ self.g).sigmoid()
        add = x @ w
        multiply = ((x.abs() + 1e-7).log() @ w).exp()
        return gate * add + (1 - gate) * multiply


class ArithmeticUnits(nn.Module):
    """One NMU output and one NAU output with learned sparse operand selection."""

    def __init__(self):
        super().__init__()
        self.multiply = nn.Parameter(torch.empty(4))
        self.add = nn.Parameter(torch.empty(4, 1))
        nn.init.uniform_(self.multiply, 0.25, 0.75)
        nn.init.xavier_uniform_(self.add)
        self.project()

    def forward(self, x):
        product = (1 + self.multiply * (x - 1)).prod(-1)
        increment = (x @ self.add).squeeze(-1)
        return torch.stack((product, increment), -1)

    def penalty(self):
        w = torch.cat([self.multiply, self.add.flatten().abs()])
        return torch.minimum(w, 1 - w).mean()

    @torch.no_grad()
    def project(self):
        self.multiply.clamp_(0, 1)
        self.add.clamp_(-1, 1)


def arithmetic(method):
    return {"mlp": MLP, "nalu": NALU, "nmu": ArithmeticUnits}[method]()


class NumericStudy:
    """Paired shuffles, identical targets and scaled losses across arithmetic models."""

    def __init__(self, rows, metadata):
        self.metadata = metadata
        self.x, self.y = examples([r for r in rows if r.split == "train"])
        self.valid = examples([r for r in rows if r.split == "validation"])
        self.scale = torch.tensor([1000.0, 12.0], dtype=torch.float64)

    def sample(self, step, cfg, log):
        if cfg.accumulate != 1 or len(self.x) % cfg.batch:
            raise ValueError("expected a whole number of minibatches per epoch")
        epoch, i = divmod(step - 1, len(self.x) // cfg.batch)
        # Weight sparsity turns on after a warmup and then ramps linearly.
        self.weight = 0.01 * min(1, max(0, 2 * step / cfg.steps - 0.5))
        order = torch.randperm(
            len(self.x), generator=torch.Generator().manual_seed(cfg.seed + epoch)
        )
        indices = order[i * cfg.batch : (i + 1) * cfg.batch]
        for index in indices.tolist():
            name = str(index)
            log["exposure"][name] = log["exposure"].get(name, 0) + 1
        return indices

    def loss(self, model, indices):
        dtype = next(model.parameters())
        pred = model(self.x[indices].to(dtype))
        loss = ((pred - self.y[indices].to(dtype)) / self.scale.to(dtype)).square().mean()
        if isinstance(model, ArithmeticUnits):
            loss = loss + self.weight * model.penalty()
        return loss, 0

    def after_update(self, model):
        if isinstance(model, ArithmeticUnits):
            model.project()

    def validate(self, model):
        x, y = (v.to(next(model.parameters())) for v in self.valid)
        diff = model(x) - y
        correct = diff.abs() < 0.5
        return {
            "loss": (diff / self.scale.to(diff)).square().mean().item(),
            "product": correct[:, 0].double().mean().item(),
            "decrement": correct[:, 1].double().mean().item(),
            "joint": correct.all(1).double().mean().item(),
        }


def supplied_features(x):
    """H only. The desired product is explicitly part of this design matrix."""
    return torch.cat([x, x[:, 0:1] * x[:, 1:2]], 1)


class ProductControl:
    def __init__(self, train):
        if any(r.split != "train" for r in train):
            raise ValueError("training rows only")
        x, y = examples(train)
        self.weight = torch.linalg.lstsq(supplied_features(x), y, driver="gelsd").solution

    def __call__(self, x):
        return supplied_features(x) @ self.weight


@torch.no_grad()
def compute(model, fields):
    """Return raw scalar predictions and formatted answers, retaining missing parses."""
    valid = [i for i, f in enumerate(fields) if f.complete]
    outputs = [(None, None)] * len(fields)
    if not valid:
        return outputs
    inputs = torch.tensor([features(fields[i]) for i in valid], dtype=torch.float64)
    control = isinstance(model, ProductControl)
    values = model(inputs if control else inputs.to(next(model.parameters()))).cpu()
    for j, row in zip(valid, values):
        if not torch.isfinite(row).all() or row.abs().max() > 10**9:
            continue
        raw = row.tolist()
        p, d = (
            Fraction(x).limit_denominator(12) if control else Fraction(round(x)) for x in raw
        )
        outputs[j] = (raw, emit(p, d, fields[j].variable))
    return outputs
