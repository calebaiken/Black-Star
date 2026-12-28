"""Adapter for the existing decoder factory, optimization loop and masked loss."""

import random

import torch

from ..generalization.partition import sha
from ..language import batch, build, losses, predict
from ..nano import T, prompt_ids
from .data import alternate, trace
from .problems import FAMILIES, LIMIT, inspect
from .schedule import ORDERS, log_visit, occurrences, plans

MODELS = {"small": "small", "nano": "baseline", "rotary": "nano"}
CONTROLS = ("heterogeneous", "trace_updates", "trace_tokens", "answer_mask", "syntax_mix")


def decoder(method, config):
    architecture, arm = method.split("_", 1)
    if arm not in ORDERS and (architecture != "small" or arm not in CONTROLS):
        raise ValueError("unregistered order or intervention")
    return build({"model": MODELS[architecture], "shape": config["small"]})


def supervision(r, arm, seed, visit):
    """Return input, masked labels and answer count. The first EOS ends inference."""
    if r.split != "train" or r.anchor:
        raise ValueError("attempted supervision on an evaluation example")
    prompt = r.prompt
    if arm == "syntax_mix" and visit % 2:
        prompt = alternate(r)
        if inspect(prompt) != r.problem or len(prompt_ids(prompt)) != len(prompt_ids(r.prompt)):
            raise ValueError("intervention changed the problem or prefix length")
    prefix = prompt_ids(prompt)
    answer = T.encode(r.answer) + [T.EOS]
    extra = T.encode(trace(r)) + [T.EOS] if arm.startswith("trace_") else []
    labels = answer + extra
    primary = len(answer)
    if arm in ("trace_tokens", "answer_mask"):
        # The same withheld answer positions in both conditions, per visit.
        rng = random.Random(f"trace/{seed}/{r.id}/{visit}")
        primary = (len(answer) + 1) // 2
        keep = set(rng.sample(range(len(answer)), primary))
        if extra:
            keep.update(rng.sample(range(len(answer), len(labels)), len(answer) - primary))
        labels = [v if i in keep else -100 for i, v in enumerate(labels)]
    return ((prefix + answer + extra)[:-1], [-100] * (len(prefix) - 1) + labels, primary)


def table(rows, arm, seed, plan, context):
    """Cache one tensor per distinct (example, variant), not evaluation rows."""
    variants = {}
    batches = []
    data = []
    for visits in occurrences(plan):
        indices = []
        for i, k in visits:
            variant = (
                k
                if arm in ("trace_tokens", "answer_mask")
                else k % 2
                if arm == "syntax_mix"
                else 0
            )
            key = i, variant
            if key not in variants:
                variants[key] = len(data)
                data.append(supervision(rows[i], arm, seed, k))
            indices.append(variants[key])
        batches.append(indices)
    x, y, primary = zip(*data)
    if max(map(len, x)) > context:
        raise ValueError("training context exceeded")
    pad = torch.nn.utils.rnn.pad_sequence
    return (
        batches,
        pad([torch.tensor(z) for z in x], batch_first=True, padding_value=T.PAD),
        pad([torch.tensor(z) for z in y], batch_first=True, padding_value=-100),
        torch.tensor(primary),
    )


class DecoderTask:
    def __init__(self, rows, metadata, cfg, *, frozen=None):
        self.metadata = metadata
        train = [r for r in rows if r.split == "train"]
        valid = [r for r in rows if r.split == "validation"]
        if len(train) + len(valid) != len(rows) or not valid:
            raise ValueError("only train and validation catalogue permitted")
        self.valid = valid
        self.valid_batch = batch(valid)
        architecture, arm = metadata["method"].split("_", 1)
        key = arm if arm in (*ORDERS, "heterogeneous") else "shuffle"
        self.plan = plans(train, cfg.seed, cfg.steps, cfg.batch, frozen=frozen)[key]
        self.metadata.update(
            order=key, ordered_sha256=sha(self.plan), multiset_sha256=sha(sorted(self.plan))
        )
        context = {"small": 64, "nano": 48, "rotary": 128}[architecture]
        self.batches, self.x, self.y, self.primary = table(
            train, arm, cfg.seed, self.plan, context
        )
        self.lengths = (self.x != T.PAD).sum(1)
        self.counts = (self.y != -100).sum(1)
        self.metadata["planned_tokens"] = int(self.counts[torch.tensor(self.batches)].sum())
        self.metadata["planned_answer_tokens"] = int(
            self.primary[torch.tensor(self.batches)].sum()
        )

    def sample(self, step, cfg, log):
        if cfg.accumulate != 1 or cfg.batch != len(self.plan[step - 1]):
            raise ValueError("schedule budget changed")
        log_visit(log, self.plan[step - 1])
        indices = self.batches[step - 1]
        log["answer_tokens"] = log.get("answer_tokens", 0) + int(self.primary[indices].sum())
        return indices

    def loss(self, model, indices):
        n = int(self.lengths[indices].max())
        pair = (self.x[indices, :n], self.y[indices, :n])
        return losses(model, pair).mean(), int(self.counts[indices].sum())

    def validate(self, model):
        errors = losses(model, self.valid_batch)
        generated = predict(model, [r.prompt for r in self.valid], limit=LIMIT)
        metrics = {"loss": errors.mean().item()}
        for family in FAMILIES:
            group = [i for i, r in enumerate(self.valid) if r.family == family]
            metrics[family + "_loss"] = errors[group].mean().item()
            metrics[family + "_exact"] = sum(
                generated[i] == self.valid[i].answer for i in group
            ) / len(group)
        return metrics
