"""Token, numeric and extraction supervision with a common answer terminator."""

import random

import torch
from torch import nn
from torch.nn import functional as F

from ..language import batch, losses, predict
from ..nano import CONFIG, T, prompt_ids
from ..rotary import PRESETS, RotaryDecoder
from ..transformer import TokenTransformer
from .interfaces import Query, role_targets, verdict
from .schedule import LEVELS, NANO, SMALL, Schedule


def decoder(method, shape):
    if method == "A_baseline":
        return TokenTransformer(**CONFIG)
    if method in SMALL:
        return TokenTransformer(T.vocab_size, **shape)
    if method not in NANO:
        raise ValueError("unknown decoder condition")
    model = RotaryDecoder(**PRESETS["nano"])
    if method == "D_extract":
        model.tagger = nn.Linear(PRESETS["nano"]["width"], 5)
    return model


def operations(row):
    a, n = int(row.coefficient), int(row.degree)
    return a * n, n - 1


def proposals(row, filtered):
    product, power = operations(row)
    # Keep the same digit length. 10 is the only two-digit output power in training.
    wrong = power + 1 if power != 9 else 8
    options = [row.answer, f"x**{power}*{product}", f"{product}*x**{wrong}"]
    if len({len(T.encode(s)) for s in options}) != 1:
        raise ValueError("unmatched label token budgets")
    if filtered:
        query = Query(row.prompt, row.domain)
        checks = [verdict(query, s) for s in options]
        if checks != ["VERIFIED", "VERIFIED", "CONTRADICTED"]:
            raise ValueError(f"candidate filter mismatch {checks}")
        options = [s if c == "VERIFIED" else options[0] for s, c in zip(options, checks)]
    return options


def suffix(row, method):
    p, d = operations(row)
    a, n, b = row.coefficient, row.degree, row.offset
    if method.startswith("derivation"):
        return f"{a}*{n}={p};{n}-1={d}"
    if method.startswith("intermediate"):
        return f"{a},{n},{b},{p},{d}"
    return ""


def training_table(rows, method, seed):
    """Target after EOS is auxiliary. It cannot contribute to earlier causal logits."""
    if any(r.split != "train" for r in rows):
        raise ValueError("evaluation data cannot be used as training labels")
    filtered = method in ("noisy", "filtered")
    masked = method.endswith("_matched") or method == "answer_mask"
    variants = 36 if masked else 3 if filtered else 1
    inputs, labels, primary, roles = [], [], [], []
    for j, r in enumerate(rows):
        prefix = prompt_ids(r.prompt)
        alternatives = proposals(r, method == "filtered") if filtered else [r.answer]
        text = suffix(r, method)
        extra = T.encode(text) + [T.EOS] if text else []
        for occurrence in range(variants):
            answer = T.encode(alternatives[occurrence % len(alternatives)]) + [T.EOS]
            target = answer + extra
            supervised = target.copy()
            if masked:
                rng = random.Random(f"mask/{seed}/{j}/{occurrence}")
                k = (len(answer) + 1) // 2
                keep = set(rng.sample(range(len(answer)), k))
                if extra:
                    keep.update(rng.sample(range(len(answer), len(target)), len(answer) - k))
                supervised = [v if i in keep else -100 for i, v in enumerate(target)]
            primary.append(sum(v != -100 for v in supervised[: len(answer)]))
            inputs.append(torch.tensor((prefix + target)[:-1]))
            labels.append(torch.tensor([-100] * (len(prefix) - 1) + supervised))
            if method == "D_extract":
                roles.append(torch.tensor(role_targets(r) + [-100] * (len(target) - 1)))
    pad = nn.utils.rnn.pad_sequence
    return (
        variants,
        pad(inputs, batch_first=True, padding_value=T.PAD),
        pad(labels, batch_first=True, padding_value=-100),
        torch.tensor(primary),
        pad(roles, batch_first=True, padding_value=-100) if roles else None,
    )


class DecoderStudy:
    def __init__(self, rows, metadata):
        self.metadata = metadata
        self.method = method = metadata["method"]
        seed = metadata["seed"]
        train = [r for r in rows if r.split == "train"]
        self.schedule = Schedule(train, method, seed)
        self.valid = [r for r in rows if r.split == "validation"]
        self.valid_batch = batch(self.valid)
        self.probe = train[::9]  # Four fixed examples per degree.
        self.variants, self.x, self.y, self.primary, self.roles = training_table(
            train, method, seed
        )
        self.scalars = torch.tensor([operations(r) for r in train]) / torch.tensor(
            [1000.0, 12.0]
        )
        if method == "filtered":
            self.metadata["filter"] = {
                "distinct_proposals": 3 * len(train),
                "rejected": len(train),
                "training_replacements": 12 * len(train),
            }

    def sample(self, step, cfg, log):
        pairs = self.schedule.sample(step, cfg, log)
        indices = [j * self.variants + occurrence % self.variants for j, occurrence in pairs]
        counts = int(self.primary[indices].sum())
        log["answer_tokens"] = log.get("answer_tokens", 0) + counts
        return indices

    def loss(self, model, indices):
        device = next(model.parameters()).device
        x, y = self.x[indices].to(device), self.y[indices].to(device)
        auxiliary = 0
        if self.method in ("C_scalar", "D_extract"):
            hidden, _ = model.hidden(x)
            logits = F.linear(hidden, model.embedding.weight)
            if self.method == "C_scalar":
                auxiliary = F.mse_loss(
                    model.aux(hidden[x == T.SEP]), self.scalars[indices].to(hidden)
                )
            else:
                auxiliary = F.cross_entropy(
                    model.tagger(hidden).transpose(1, 2), self.roles[indices].to(device)
                )
        else:
            logits = model(x)
        error = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
        count = (y != -100).sum(1)
        return (error.sum(1) / count).mean() + auxiliary, int(count.sum())

    def validate(self, model):
        loss = losses(model, self.valid_batch)
        out = {"loss": loss.mean().item()}
        for level in LEVELS:
            idx = [j for j, r in enumerate(self.valid) if r.level == level]
            out[str(level)] = loss[idx].mean().item()
        for name, rows in [("train", self.probe), ("validation", self.valid)]:
            predictions = predict(model, [r.prompt for r in rows])
            ok = [int(s == r.answer) for s, r in zip(predictions, rows)]
            out[name + "_exact"] = sum(ok) / len(ok)
            for level in LEVELS:
                group = [v for v, r in zip(ok, rows) if r.level == level]
                out[f"{name}_exact_{level}"] = sum(group) / len(group)
        return out
