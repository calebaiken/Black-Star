"""Matched ablations on public observations and grammar words. No example metadata here."""

import time
from dataclasses import asdict, dataclass, replace
from math import comb
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from ..generalization.train import digest_weights
from .domains import Observation, grammar
from .ir import identifier
from .model import numeric_features, token
from .panel_verify import reconstructed_actions

MAIN = tuple(f"A{i}" for i in range(11)) + ("uniform", "shortest")
SECONDARY = (
    "no_complexity",
    "no_novelty",
    "no_hard_negative",
    "unordered",
    "half_observations",
    "width16",
    "two_atoms",
)
SEEDS = (17, 43, 71, 101, 139)


@dataclass(frozen=True)
class Setting:
    arm: str
    width: int = 32
    steps: int = 24
    hard_negative: bool = True
    canonical: bool = True
    fraction: int = 1
    atoms: int = 3
    complexity: float = 0.03
    redundancy: float = 0.05


def setting(name):
    if name in MAIN:
        return Setting(name)
    changes = {
        "no_complexity": {"complexity": 0.0},
        "no_novelty": {"redundancy": 0.0},
        "no_hard_negative": {"hard_negative": False},
        "unordered": {"canonical": False},
        "half_observations": {"fraction": 2},
        "width16": {"width": 16},
        "two_atoms": {"atoms": 2},
    }
    return replace(Setting("A8"), **changes[name])


def exposed(obs, config):
    return Observation(obs.domain, obs.rows[: max(1, len(obs.rows) // config.fraction)])


def features(obs):
    # A symbolic view of the SAME ordered integer observations. Fixed digit/place/slot vocabulary.
    ids = []
    for i, row in enumerate(obs.rows):
        for j, v in enumerate(row):
            for pos, ch in enumerate(str(v)):
                digit = 10 if ch == "-" else int(ch)
                ids.append(1 + ((4 * i + j) * 139 + pos * 17 + digit) % 1021)
    return numeric_features(obs.rows), torch.tensor(ids, dtype=torch.long)


def word(terms, canonical=True, salt=0):
    ts = list(terms)
    if not canonical:
        Random(identifier([salt, ts])).shuffle(ts)
    return [token(i) for i in ts] + [0] * (3 - len(ts))


class Reader(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.numeric = nn.Sequential(nn.Linear(1536, width), nn.LayerNorm(width), nn.Tanh())
        self.digits = nn.Embedding(1022, width, padding_idx=0)
        self.lexical = nn.Sequential(nn.Linear(width, width), nn.LayerNorm(width), nn.Tanh())
        self.actions = nn.Linear(width, 25)
        self.length = nn.Linear(width, 3)
        self.embedding = nn.Embedding(25, width, padding_idx=0)
        self.expression = nn.Sequential(
            nn.Linear(3 * width, width), nn.LayerNorm(width), nn.Tanh()
        )
        self.predict = nn.Sequential(
            nn.Linear(width, width), nn.Tanh(), nn.Linear(width, width)
        )

    def context(self, nums, digits, arm):
        n = self.numeric(nums)
        s = self.lexical(self.digits(digits).sum(1) / digits.ne(0).sum(1, keepdim=True).sqrt())
        if arm == "A3":
            return s
        if arm == "A4":
            return n
        return (n + s) / 2

    def symbols(self, ids):
        return self.expression(self.embedding(ids).flatten(1))

    def logits(self, z, ids, arm):
        direct = self.actions(z).gather(1, ids).masked_fill(ids == 0, 0).sum(1)
        direct += self.length(z).gather(1, (ids.ne(0).sum(1) - 1)[:, None]).flatten()
        if arm == "A4":
            return direct
        return direct + 3 * F.cosine_similarity(z, self.symbols(ids))


def fit(domain, name, seed, pairs):
    config = setting(name)
    torch.manual_seed(seed)
    clock = time.perf_counter()
    cpu = time.process_time()
    model = Reader(config.width)
    initial = digest_weights(model)
    rng = Random(seed)
    labels = [c for _, c in pairs]
    if name == "A2":
        # A nonzero cyclic shift is a derangement of distinct parents.
        offset = rng.randrange(1, len(labels))
        labels = labels[offset:] + labels[:offset]
    inputs = [features(exposed(o, config)) for o, _ in pairs]
    nums = torch.stack([v[0] for v in inputs])
    digits = nn.utils.rnn.pad_sequence([v[1] for v in inputs], batch_first=True)
    ids = torch.tensor([word(c.terms, config.canonical, seed) for c in labels])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    schedule = Random(seed)
    batches = []
    steps = 0 if name == "A1" else config.steps
    train_start = time.process_time()
    for _ in range(steps):
        batch = schedule.sample(range(len(pairs)), 8)
        batches.append(batch)
        z = model.context(nums[batch], digits[batch], config.arm)
        y = ids[batch]
        positive = model.logits(z, y, config.arm)
        negative = model.logits(z, y.roll(1, 0), config.arm)
        loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
        if config.hard_negative:
            bad = y.clone()
            # Flip one sign other than the leading canonical atom (also valid in unordered views).
            for i, k in enumerate(batch):
                signed = labels[k].terms[-1]
                bad[i, y[i] == token(signed)] = token(-signed)
            loss += F.softplus(model.logits(z, bad, config.arm)).mean()
        multi = torch.zeros(len(batch), 25).scatter_(1, y, 1)
        loss += F.binary_cross_entropy_with_logits(model.actions(z)[:, 1:], multi[:, 1:])
        loss += F.cross_entropy(model.length(z), y.ne(0).sum(1) - 1)
        sym = model.symbols(y)
        if config.arm in ("A6", "A8"):
            loss += 0.1 * F.mse_loss(z, sym)
        if config.arm in ("A7", "A8"):
            loss += 0.1 * F.mse_loss(model.predict(z), sym.detach())
        if config.arm in ("A6", "A7", "A8"):
            loss += 0.1 * sum(F.relu(0.25 - (v.var(0) + 1e-4).sqrt()).mean() for v in (z, sym))
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 2, error_if_nonfinite=True)
        optimizer.step()
    optimizer_cpu = time.process_time() - train_start if steps else 0.0
    touched = sum(p.numel() for p in model.parameters() if p.grad is not None)
    model.eval()
    return model, {
        "domain": domain,
        "arm": name,
        "seed": seed,
        "config": asdict(config),
        "initial": initial,
        "weights": digest_weights(model),
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "training_examples": len(pairs) if steps else 0,
        "optimizer_steps": steps,
        "training_exposure": steps * 8,
        "batch_digest": identifier(batches),
        "training_cpu_s": time.process_time() - cpu,
        "training_wall_s": time.perf_counter() - clock,
        "optimizer_cpu_s": optimizer_cpu,
        "gradient_trained_parameters": touched,
    }


class Search:
    """A stream emits each attempted complete proposal before any grading or deduplication."""

    def __init__(self, domain, name, model, archive):
        self.name = name
        self.config = setting(name)
        self.model = model
        size = 12 if domain == "A" else 10
        self.grammar_size = sum(
            comb(size, n) * 2 ** (n - 1) for n in range(1, self.config.atoms + 1)
        )
        self.archive = tuple(sum(1 << token(t) for t in terms) for terms in archive)

    def stream(self, obs, seed, info):
        # All controls get the same table and grammar. Order randomization has no access to labels.
        rng = Random(seed)
        name = self.name
        if name == "A0":
            for t in reconstructed_actions(obs, limit=self.config.atoms):
                yield t, None
            return
        programs = (c for c in grammar(obs.domain) if len(c.terms) <= self.config.atoms)
        if name in ("uniform", "shortest"):
            if name == "uniform":
                programs = list(programs)
                rng.shuffle(programs)
            for c in programs:
                yield c.terms, None
            return
        with torch.no_grad():
            n, s = features(obs)
            z = self.model.context(n[None], s[None], self.config.arm)
            if name == "A10":
                length = self.model.length(z)[0].softmax(0).tolist()
                weights = self.model.actions(z)[0].softmax(0).tolist()
            else:
                pool = list(programs)
                ids = torch.tensor([word(c.terms, self.config.canonical, seed) for c in pool])
                penalty = []
                for c in pool:
                    mask = sum(1 << token(t) for t in c.terms)
                    redundancy = max(
                        ((mask & t).bit_count() / (mask | t).bit_count() for t in self.archive),
                        default=0,
                    )
                    penalty.append(
                        self.config.complexity * len(c.terms)
                        + self.config.redundancy * redundancy
                    )
                score = self.model.logits(z.expand(len(ids), -1), ids, self.config.arm)
                confidences = score.sigmoid().tolist()
                order = (
                    (score - torch.tensor(penalty))
                    .argsort(descending=True, stable=True)
                    .tolist()
                )
                info["pool_scored"] = len(order)
        if name == "A10":
            # Sample a length, unsigned atoms without replacement, then their signs. No expression list lookup.
            while True:
                size = rng.choices((1, 2, 3), weights=length)[0]
                rest = list(range(1, 13 if obs.domain == "A" else 11))
                support = []
                for _ in range(size):
                    k = rng.choices(
                        rest, weights=[weights[token(i)] + weights[token(-i)] for i in rest]
                    )[0]
                    rest.remove(k)
                    support.append(k)
                support.sort()
                terms = (
                    support[0],
                    *(
                        rng.choices([k, -k], weights=[weights[token(k)], weights[token(-k)]])[0]
                        for k in support[1:]
                    ),
                )
                with torch.no_grad():
                    conf = (
                        self.model.logits(z, torch.tensor([word(terms)]), "A8").sigmoid().item()
                    )
                yield terms, conf
        else:
            for i in order:
                t = pool[i].terms
                if name == "A9":
                    t = next(reconstructed_actions(obs, [abs(k) for k in t]), None)
                yield t, confidences[i] if name != "A9" else None
