"""Masked supervision, difficulty schedules and greedy decoding for the frozen study."""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.nn import functional as F

from .nano import CONFIG, T, prompt_ids
from .sentinel import ONE, equivalent
from .training import Settings, fingerprint, fit, load
from .transfer import partitions
from .transformer import TokenTransformer

METHODS = ("mixed", "curriculum", "replay", "adaptive", "derivation", "filtered", "combined")


def build(spec):
    if spec["model"] == "baseline":
        return TokenTransformer(**CONFIG)
    if spec["model"] == "small":
        return TokenTransformer(T.vocab_size, **spec["shape"])
    from .rotary import PRESETS, RotaryDecoder

    return RotaryDecoder(**PRESETS[spec["model"]])


def batch(rows, derive=False, answers=None):
    xs, ys = [], []
    for i, row in enumerate(rows):
        prefix = prompt_ids(row.prompt)
        answer = row.answer if answers is None else answers[i]
        if derive:
            answer += "|" + ";".join(row.steps)
        target = T.encode(answer) + [T.EOS]
        xs.append(torch.tensor((prefix + target)[:-1]))
        ys.append(torch.tensor([-100] * (len(prefix) - 1) + target))
    pad = torch.nn.utils.rnn.pad_sequence
    return pad(xs, batch_first=True, padding_value=T.PAD), pad(
        ys, batch_first=True, padding_value=-100
    )


def losses(model, pair):
    device = next(model.parameters()).device
    x, y = (v.to(device) for v in pair)
    logits = model(x)
    loss = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
    return loss.sum(1) / (y != -100).sum(1)


class Transfer:
    def __init__(self, spec):
        rows = partitions(spec["size"])
        self.train = [r for r in rows if r.split == "train"]
        valid = [r for r in rows if r.split == "validation"]
        self.valid = batch(valid)
        self.groups = {
            i: [j for j, r in enumerate(self.train) if r.difficulty == i] for i in (1, 2, 3)
        }
        self.probes = {
            i: [j for j, r in enumerate(valid) if r.difficulty == i] for i in (1, 2, 3)
        }
        self.method = spec["method"]
        if self.method == "auxiliary":
            if spec["model"] != "nano":
                raise ValueError("auxiliary study requires rotary nano")
            from .structure import coefficients

            self.targets = torch.tensor(
                [coefficients(r.answer) for r in self.train]
            ) / torch.tensor([100.0, 5.0])
        elif self.method not in METHODS:
            raise ValueError(self.method)
        self.metadata = {
            "spec": spec,
            "sha256": fingerprint(rows),
            "tokenizer": T.VERSION,
            "version": rows[0].version,
            "source": rows[0].provenance,
            "train": len(self.train),
        }
        derive = self.method in ("derivation", "combined")
        self.examples = batch(self.train, derive)
        if self.method in ("filtered", "combined"):
            # Keep one verified alternative per target, reject corrupted candidates.
            answers = []
            for row in self.train:
                a, b = row.answer.split("*", 1)
                candidates = [row.distractor, f"{b}*{a}"]
                approved = [v for v in candidates if equivalent(v, row.answer, {"x": ONE})]
                if len(approved) != 1 or row.distractor in approved:
                    raise ValueError("candidate filter failed")
                answers.extend(approved)
            self.examples = batch(
                2 * self.train, derive, [r.answer for r in self.train] + answers
            )

    def sample(self, step, cfg, log):
        stage = min(3, 1 + 3 * (step - 1) // cfg.steps)
        levels = [self.train[i].difficulty for i in range(len(self.train))]
        if self.method == "curriculum":
            levels = [stage] * cfg.batch
        elif self.method in ("replay", "combined"):
            levels = [
                stage if stage == 1 or random.random() < 0.75 else random.randrange(1, stage)
                for _ in range(cfg.batch)
            ]
        elif self.method == "adaptive":
            latest = next(
                (r["validation"] for r in reversed(log["history"]) if "validation" in r), None
            )
            weights = [latest[str(i)] + 0.01 if latest else 1 for i in self.groups]
            levels = random.choices([1, 2, 3], weights, k=cfg.batch)
        else:
            levels = random.choices(levels, k=cfg.batch)
        log["exposure"] = dict(Counter(log["exposure"]) + Counter(map(str, levels)))
        idx = [random.choice(self.groups[i]) for i in levels]
        if self.method in ("filtered", "combined"):
            idx = [i + random.randrange(2) * len(self.train) for i in idx]
        return idx

    def loss(self, model, indices):
        pair = tuple(v[indices] for v in self.examples)
        tokens = int((pair[1] != -100).sum())
        if self.method == "auxiliary":
            device = next(model.parameters()).device
            x, y = (v.to(device) for v in pair)
            logits, aux = model(x, auxiliary=True)
            aux = aux[x == T.SEP]
            ce = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")
            return (ce.sum(1) / (y != -100).sum(1)).mean() + F.mse_loss(
                aux, self.targets[indices].to(aux)
            ), tokens
        return losses(model, pair).mean(), tokens

    def validate(self, model):
        loss = losses(model, self.valid)
        result = {"loss": loss.mean().item()}
        for k, idx in self.probes.items():
            result[str(k)] = loss[idx].mean().item()
            result[f"train{k}"] = (
                losses(model, tuple(t[self.groups[k]] for t in batch(self.train))).mean().item()
            )
        return result


@torch.no_grad()
def greedy_tokens(model, prompts, limit=25, derive=False):
    """Batch equal-length prefixes, preserving missing stops separately from bad bytes."""
    context = len(model.angles) if hasattr(model, "angles") else len(model.decoder.position)
    groups = defaultdict(list)
    for i, prompt in enumerate(prompts):
        groups[len(prompt_ids(prompt))].append(i)
    output = [None] * len(prompts)
    for length, indices in groups.items():
        ids = torch.tensor(
            [prompt_ids(prompts[i]) for i in indices], device=next(model.parameters()).device
        )
        stop = T.encode("|")[0] if derive else T.EOS
        done = torch.zeros(len(indices), dtype=torch.bool, device=ids.device)
        cache = None
        if length > context:
            raise ValueError("prompt exceeds model context")
        for _ in range(min(limit, context - length + 1)):
            if hasattr(model, "decode"):
                logits, cache = model.decode(ids if cache is None else ids[:, -1:], cache)
            else:
                logits = model(ids)
            token = logits[:, -1].argmax(-1)
            ids = torch.cat((ids, token[:, None]), 1)
            done |= token == stop
            if done.all():
                break
        for i, tail in zip(indices, ids[:, length:].tolist()):
            if stop in tail:
                output[i] = tail[: tail.index(stop)]
    return output


def predict(model, prompts, limit=25, derive=False):
    """Decode answer text, preserving the original None convention on either failure."""
    output = []
    for tail in greedy_tokens(model, prompts, limit, derive):
        try:
            output.append(T.decode(tail) if tail is not None else None)
        except ValueError:
            output.append(None)
    return output


def restore(path):
    state = load(path)
    meta = state["meta"] if "meta" in state else state["log"]["meta"]
    if meta["task"]["tokenizer"] != T.VERSION:
        raise ValueError("incompatible tokenizer")
    spec = meta["task"]["spec"]
    model = build(spec).to(dtype=getattr(torch, meta["settings"]["precision"]))
    model.load_state_dict(state["model"])
    return model.eval(), meta


def evaluate(path):
    model, meta = restore(path)
    spec = meta["task"]["spec"]
    rows = partitions(spec["size"])
    if fingerprint(rows) != meta["task"]["sha256"]:
        raise ValueError("dataset mismatch")
    answers = predict(
        model, [r.prompt for r in rows], derive=spec["method"] in ("combined", "derivation")
    )
    scores = {}
    for r, a in zip(rows, answers):
        score = scores.setdefault(
            r.split, {"count": 0, "exact": 0, "verified": 0, "invalid": 0}
        )
        score["count"] += 1
        score["exact"] += int(a == r.answer)
        try:
            if a is None:
                raise ValueError
            score["verified"] += int(equivalent(a, r.answer, {"x": ONE, "y": ONE}))
        except ValueError:
            score["invalid"] += 1
    return scores


def experiment(config, directory, resume=False):
    for model in config["models"]:
        for method in config["methods"]:
            for seed in config["seeds"]:
                spec = {
                    "model": model,
                    "method": method,
                    "shape": config.get("shape", {}),
                    "size": config["size"],
                }
                cfg = Settings(seed=seed, **config["training"])
                out = Path(directory) / f"{model}-{method}-{seed}"
                log = fit(
                    lambda spec=spec: build(spec),
                    Transfer(spec),
                    cfg,
                    out,
                    resume=resume and (out / "last.pt").exists(),
                )
                scores = evaluate(out / "last.pt")
                (out / "scores.json").write_text(json.dumps(scores, indent=2) + "\n")
                print(
                    out, log["step"], round(log["seconds"], 2), scores["parameter"], flush=True
                )
