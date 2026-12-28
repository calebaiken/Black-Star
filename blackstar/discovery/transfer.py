"""Domain-private input/output maps around a single shared residual encoder."""

import math
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from ..conjecture.domains import Observation, grammar
from ..conjecture.model import token

ARMS = {"A": ("C1", "C4", "C5", "C6", "C7", "C8"), "B": ("C2", "C3", "C5", "C6", "C7", "C8")}


def other(domain):
    return "A" if domain == "B" else "B"


def features(obs):
    if type(obs) is not Observation or set(vars(obs)) != {"domain", "rows"}:
        raise ValueError("expected only a domain and numerical observations")
    vals = [math.copysign(math.log1p(abs(v)), v) / 8 for row in obs.rows for v in row]
    if len(vals) > 64:
        raise ValueError("observation exceeds adapter capacity")
    return torch.tensor(vals + [0.0] * (64 - len(vals)), dtype=torch.float32)


class Network(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.adapters = nn.ModuleDict({d: nn.Linear(64, width) for d in "AB"})
        self.shared = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width)
        )
        self.heads = nn.ModuleDict({d: nn.Linear(width, 27) for d in "AB"})

    def encode(self, x, domain):
        h = self.adapters[domain](x).tanh()
        return (h + self.shared(h)).tanh()

    def forward(self, x, domain):
        return self.heads[domain](self.encode(x, domain))


def tensors(pairs):
    x = torch.stack([features(o) for o, c in pairs])
    y = torch.zeros(len(pairs), 24)
    for i, (_, c) in enumerate(pairs):
        for t in c.terms:
            y[i, token(t) - 1] = 1
    return x, y


def synthetic(n, seed):
    # A fixed random linear multilabel classification task with no mathematical observations.
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 64, generator=gen)
    teacher = torch.randn(64, 24, generator=torch.Generator().manual_seed(81377))
    y = torch.zeros(n, 24).scatter_(1, (x @ teacher).topk(2, dim=1).indices, 1)
    return x, y


def minibatch(bank, arm, target, step, cfg, seed):
    half = cfg["steps"] // 2
    phase = int(step >= half)
    local = step % half
    src = other(target)
    d = target if phase or arm in ("C1", "C2") else src
    if arm == "C5":
        d = target if local % 2 else src
    x, y = bank[d, phase]
    n = len(x)
    # Cycle through deterministic permutations; every arm sees the same index schedule.
    if arm == "C5":
        indices = list(range(n // 2)) if d == src else list(range(n // 2, n))
        local //= 2
    else:
        indices = list(range(n))
    count = cfg["batch"]
    chosen = []
    for position in range(local * count, (local + 1) * count):
        epoch, idx = divmod(position, len(indices))
        if idx == 0 or not chosen:
            order = indices.copy()
            Random((seed + 1) * 1000003 + phase * 733 + epoch).shuffle(order)
        chosen.append(order[idx])
    if not phase and arm == "C6":
        x, y = bank["unrelated", phase]
    if not phase and arm == "C8":
        return d, x[chosen], y[[(i + 1) % n for i in chosen]]
    return d, x[chosen], y[chosen]


def update(model, opt, batch, frozen):
    d, x, y = batch
    logits = model(x, d)
    loss = F.binary_cross_entropy_with_logits(logits[:, :24], y) + F.cross_entropy(
        logits[:, 24:], y.sum(1).long() - 1
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
    if frozen:
        for p in model.shared.parameters():
            p.grad = None
    opt.step()
    return float(loss.detach())


def grammar_table(domain):
    words = tuple(c.terms for c in grammar(domain))
    table = torch.zeros(len(words), 27)
    for i, w in enumerate(words):
        table[i, [token(t) - 1 for t in w]] = 1
        table[i, 23 + len(w)] = 1
    return words, table


@torch.inference_mode()
def propose(model, obs, table, k):
    words, indicators = table
    logits = model(features(obs)[None], obs.domain)[0]
    # Independent Bernoulli log odds differ by the sum of active logits; length is categorical.
    scores = indicators @ logits
    return [words[i] for i in torch.argsort(scores, descending=True, stable=True)[:k].tolist()]


def weights(model):
    from ..generalization.train import digest_weights

    return digest_weights(model)
