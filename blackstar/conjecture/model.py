"""Small paired CPU models. Grammar actions are local to the experiment's fixed domain."""

import math
from dataclasses import dataclass
from numbers import Integral
from random import Random

import torch
from torch import nn
from torch.nn import functional as F

from ..jepa.diagnostics import covariance
from .ir import LIMIT, Candidate

ARMS = ("observation", "joint", "alignment", "predictive", "combined")
VERSION = "conjecture-actions-1"
WIDTH = 64
STOP = 0
# Signed atom tokens 1..24. Separate start/pad tokens for encoding and decoding.
START, PAD = 25, 26


def token(t):
    return 2 * abs(t) - (1 if t > 0 else 0)


def term(k):
    return (k + 1) // 2 if k % 2 else -(k // 2)


def tokens(candidates, reverse=False):
    rows = []
    for c in candidates:
        ts = c.terms[::-1] if reverse else c.terms
        rows.append([START, *map(token, ts), STOP] + [PAD] * (3 - len(ts)))
    return torch.tensor(rows, dtype=torch.long)


def numeric_features(rows):
    """Fixed 128 x 4 scalar table flattened in order. No fitted test statistics."""
    if isinstance(rows, torch.Tensor):
        rows = rows.detach().cpu().tolist()
    if not 1 <= len(rows) <= 128 or any(not 1 <= len(row) <= 4 for row in rows):
        raise ValueError("observation exceeds sequence or channel limit")
    # Channel presence distinguishes padding from a measured zero.
    out = torch.zeros(128, 4, 3)
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            if type(v) is not int and isinstance(v, Integral):
                v = int(v)
            if isinstance(v, int) and v.bit_length() > 1023:
                magnitude = math.log(abs(v))
            else:
                if not math.isfinite(v):
                    raise ValueError("nonfinite observation")
                magnitude = math.log1p(abs(v))
            out[i, j] = torch.tensor([int(v > 0) - int(v < 0), magnitude / 8, 1.0])
    return out.flatten()


class Symbolic(nn.Module):
    """Two self-attention blocks over ordered signed atoms, with start/stop markers."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(27, WIDTH, padding_idx=PAD)
        self.position = nn.Embedding(5, WIDTH)
        self.blocks = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(WIDTH, 4, 96, dropout=0.05, batch_first=True)
                for _ in range(2)
            )
        )

    def forward(self, ids):
        z = self.embedding(ids) + self.position(torch.arange(ids.size(1)))
        for block in self.blocks:
            z = block(z, src_key_padding_mask=ids.eq(PAD))
        return z[:, 0]


def allowed(prefix, domain):
    if len(prefix) == 3:
        return [STOP]
    floor = abs(prefix[-1]) + 1 if prefix else 1
    return ([STOP] if prefix else []) + [
        token(sign * i)
        for i in range(floor, LIMIT[domain] + 1)
        for sign in ((1, -1) if prefix else (1,))
    ]


def legal_mask(ids, domain):
    """Predict the token following each prefix. START has no previous atom."""
    prev = ids[:, :-1, None]
    actions = torch.arange(25).view(1, 1, -1)
    later = (actions + 1) // 2 > (prev + 1) // 2
    mask = torch.where(prev == START, actions % 2 == 1, later | (actions == STOP))
    mask &= actions <= 2 * LIMIT[domain]
    mask[:, 3] = actions.eq(STOP)
    return mask


class Proposer(nn.Module):
    def __init__(self, domain):
        super().__init__()
        self.domain = domain
        self.observation = nn.Sequential(
            nn.Linear(128 * 4 * 3, 96), nn.LayerNorm(96), nn.Tanh(), nn.Linear(96, WIDTH)
        )
        self.symbolic = Symbolic()
        self.actions = nn.Embedding(27, WIDTH)
        self.decoder = nn.GRU(WIDTH, WIDTH, batch_first=True)
        self.out = nn.Linear(WIDTH, 25)
        self.predictor = nn.Sequential(nn.Linear(WIDTH, 96), nn.Tanh(), nn.Linear(96, WIDTH))

    def action_scores(self, z, ids):
        states, _ = self.decoder(self.actions(ids[:, :-1]), z.unsqueeze(0).contiguous())
        logits = self.out(states).masked_fill(~legal_mask(ids, self.domain), -1e8)
        targets = ids[:, 1:]
        lp = logits.log_softmax(-1).gather(-1, targets.clamp_max(24).unsqueeze(-1)).squeeze(-1)
        return lp.masked_fill(targets == PAD, 0).sum(-1)

    def compatibility(self, z, s):
        return 5 * F.cosine_similarity(z, s, dim=-1)

    def score(self, z, ids, arm):
        lp = self.action_scores(z, ids)
        if arm != "observation":
            lp = lp + F.logsigmoid(self.compatibility(z, self.symbolic(ids)))
        return lp


def hard_negative(c):
    if len(c.terms) > 1:
        return Candidate(c.domain, (*c.terms[:-1], -c.terms[-1]))
    return Candidate(c.domain, (abs(c.terms[0]) % LIMIT[c.domain] + 1,))


def losses(model, x, targets, arm):
    if arm not in ARMS:
        raise ValueError("unknown arm")
    z = model.observation(x)
    ids = tokens(targets)
    teacher = -model.action_scores(z, ids).mean()
    s = model.symbolic(ids)
    neg = model.symbolic(tokens([hard_negative(c) for c in targets]))
    # Compute the same forward paths in all arms, including dropout RNG calls.
    unmatched = torch.tensor([c != targets[i - 1] for i, c in enumerate(targets)])
    joint = (
        F.softplus(-model.compatibility(z, s))
        + F.softplus(model.compatibility(z, neg))
        + unmatched * F.softplus(model.compatibility(z, s.roll(1, 0)))
    ).sum() / (2 * len(s) + unmatched.sum())
    align = F.mse_loss(z, s)
    predict = F.mse_loss(model.predictor(z), s.detach())
    variance = sum(
        F.relu(0.25 - (h.var(0, unbiased=False) + 1e-4).sqrt()).mean() for h in (s, z)
    )
    return (
        teacher
        + (arm != "observation") * joint
        + 0.1
        * (
            (arm in ("alignment", "combined")) * align
            + (arm in ("predictive", "combined")) * predict
            + (arm not in ("observation", "joint")) * variance
        )
    )


@torch.no_grad()
def construct(model, z, *, width=8, sample=False, seed=0):
    """Expand grammar actions only. No pool argument. Return completed proposals and work."""
    rng = Random(seed)
    beams = [((), 0.0, z[0])]
    complete = {}
    expansions = 0
    for _ in range(4):
        if not beams:
            break
        ids = torch.tensor([[token(p[-1]) if p else START] for p, _, _ in beams])
        h = torch.stack([state for _, _, state in beams])[None]
        states, h = model.decoder(model.actions(ids), h)
        logits = model.out(states[:, 0])
        children = []
        for i, (p, score, _) in enumerate(beams):
            valid = allowed(p, model.domain)
            lp = logits[i, valid].log_softmax(-1).tolist()
            for a, v in zip(valid, lp):
                expansions += 1
                total = score + v
                if a == STOP:
                    complete[p] = total
                else:
                    priority = total
                    if sample:
                        priority -= math.log(-math.log(max(1e-12, rng.random())))
                    children.append((priority, p + (term(a),), total, h[0, i]))
        children.sort(key=lambda row: row[0], reverse=True)
        beams = [(p, score, state) for _, p, score, state in children[:width]]
    return [Candidate(model.domain, p) for p in complete], expansions


@torch.no_grad()
def diagnostics(model, cases):
    labels = [c.family for c in cases]
    targets = [c.truth for c in cases]
    zs = model.symbolic(tokens(targets))
    zo = model.observation(torch.stack([numeric_features(c.observation.rows) for c in cases]))
    out = {}
    for name, z in (("symbolic", zs), ("observation", zo)):
        metrics = covariance(z)
        sim = F.normalize(z) @ F.normalize(z).T
        metrics = {
            k: metrics[k]
            for k in ("collapsed", "mean_variance", "effective_rank", "leading_fraction")
        }
        for same, key in ((True, "within_family"), (False, "between_family")):
            vals = [
                sim[i, j]
                for i in range(len(z))
                for j in range(i)
                if (labels[i] == labels[j]) == same
            ]
            metrics[key] = float(torch.stack(vals).mean()) if vals else None
        out[name] = metrics
    for name, ids in (
        ("commuted_same", tokens(targets, True)),
        ("changed_atom", tokens([hard_negative(c) for c in targets])),
    ):
        out[name] = float(F.cosine_similarity(zs, model.symbolic(ids)).mean())
    return out


@dataclass(frozen=True)
class ScoreWeights:
    alpha: float = 1.0
    beta: float = 0.02
    gamma: float = 0.0
    delta: float = 0.0
    epsilon: float = 0.0

    def __post_init__(self):
        if not all(
            math.isfinite(v)
            for v in (self.alpha, self.beta, self.gamma, self.delta, self.epsilon)
        ):
            raise ValueError("expected five finite score weights")


DEFAULT_WEIGHTS = ScoreWeights()
