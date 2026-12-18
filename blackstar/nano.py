"""Train and evaluate a small answer-only causal decoder on Academy problems."""

from collections import defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .sentinel import ONE, equivalent
from .tokenizer import ScientificTokenizer as T
from .transformer import TokenTransformer

CONFIG = {"vocab": T.vocab_size, "width": 144, "heads": 4, "layers": 4, "context": 48}


def prompt_ids(prompt):
    return [T.BOS, *T.encode(prompt), T.SEP]


def training_tensors(rows, context):
    sequences, labels = [], []
    for row in rows:
        if row.split != "train":
            raise ValueError("evaluation data in training batch")
        prefix = prompt_ids(row.prompt)
        target = T.encode(row.answer) + [T.EOS]
        if len(prefix) + len(target) - 1 > context:
            raise ValueError("example exceeds context")
        sequences.append(torch.tensor((prefix + target)[:-1]))
        labels.append(torch.tensor([-100] * (len(prefix) - 1) + target))
    pad = torch.nn.utils.rnn.pad_sequence
    return pad(sequences, batch_first=True, padding_value=T.PAD), pad(
        labels, batch_first=True, padding_value=-100
    )


@torch.no_grad()
def generate(model, prompts, limit=12):
    """Decode equally long prefixes, never providing ground truth answer lengths."""
    ids = torch.tensor([prompt_ids(p) for p in prompts])
    start = ids.size(1)
    done = torch.zeros(len(prompts), dtype=torch.bool)
    for _ in range(limit):
        next_id = model(ids)[:, -1].argmax(-1)
        ids = torch.cat([ids, next_id[:, None]], dim=1)
        done |= next_id == T.EOS
        if done.all():
            break
    answers = []
    for tokens in ids[:, start:].tolist():
        try:
            answers.append(T.decode(tokens[: tokens.index(T.EOS)]))
        except ValueError:
            answers.append(None)
    return answers


def verify(answer, reference):
    if answer is None:
        return "undecodable"
    try:
        return "verified" if equivalent(answer, reference, {"x": ONE}) else "mismatch"
    except ValueError:
        return "unsupported"


def evaluate(model, rows):
    model.eval()
    groups = defaultdict(list)
    for row in rows:
        groups[len(prompt_ids(row.prompt))].append(row)
    scores = {}
    for group in groups.values():
        for i in range(0, len(group), 64):
            batch = group[i : i + 64]
            for row, answer in zip(batch, generate(model, [r.prompt for r in batch])):
                entry = scores.setdefault(
                    row.family,
                    {
                        "total": 0,
                        "exact": 0,
                        "verified": 0,
                        "undecodable": 0,
                        "unsupported": 0,
                        "mismatch": 0,
                    },
                )
                entry["total"] += 1
                entry["exact"] += int(answer == row.answer)
                entry[verify(answer, row.answer)] += 1
    return scores


def train(rows, steps=1200, seed=7, config=None, schedule="mixed"):
    if steps < 1 or schedule not in ("mixed", "curriculum"):
        raise ValueError("invalid training configuration")
    torch.manual_seed(seed)
    model = TokenTransformer(**(config or CONFIG))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.0001)
    x, y = training_tensors(rows, len(model.decoder.position))
    eligible = torch.arange(len(rows))
    history = []
    for i in range(steps):
        if schedule == "curriculum" and i in {0, steps // 5, 2 * steps // 5}:
            level = 1 + int(i >= steps // 5) + int(i >= 2 * steps // 5)
            families = ("add", "linear", "power")[:level]
            eligible = torch.tensor([j for j, r in enumerate(rows) if r.family in families])
        idx = eligible[torch.randint(len(eligible), (32,))]
        logits = model(x[idx])
        loss = F.cross_entropy(logits.flatten(0, 1), y[idx].flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        lr.step()
        if i == 0 or (i + 1) % 100 == 0 or i + 1 == steps:
            history.append({"step": i + 1, "batch_loss": loss.item()})
            print(history[-1], flush=True)
    return model, history


def load(path: Path):
    snapshot = torch.load(path, weights_only=True, map_location="cpu")
    if snapshot["tokenizer"] != T.VERSION:
        raise ValueError("incompatible tokenizer version")
    model = TokenTransformer(**snapshot["config"])
    model.load_state_dict(snapshot["state_dict"])
    return model.eval()
