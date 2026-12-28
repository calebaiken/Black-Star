"""Matched exploratory interventions. Training never loads the new probes."""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from ..nano import T, prompt_ids
from ..training import Settings, fingerprint, fit, load
from .arithmetic import ArithmeticUnits, NumericStudy
from .interfaces import OTHER, VARIABLE, A, B, N, read_fields, role_targets
from .manifest import file_sha
from .partition import public_rows, sha, write
from .probes import configuration
from .train import configuration as primary_config
from .train import digest_weights


class SignedStudy(NumericStudy):
    def sample(self, step, cfg, log):
        indices = super().sample(step, cfg, log)
        epoch = (step - 1) // (len(self.x) // cfg.batch)
        return indices, epoch

    def loss(self, model, selection):
        idx, epoch = selection
        x = self.x[idx].clone()
        phase = (idx + epoch) % 4
        method = self.metadata["method"]
        if method in ("signed_coefficient", "both_signed"):
            x[:, 0] *= 1 - 2 * (phase % 2)
        if method in ("signed_constant", "both_signed"):
            x[:, 2] *= 1 - 2 * (phase // 2)
        target = torch.stack([x[:, 0] * x[:, 1], x[:, 1] - 1], 1)
        loss = ((model(x) - target) / self.scale).square().mean()
        return loss + self.weight * model.penalty(), 0


class Reader(nn.Module):
    def __init__(self, causal, width, heads, layers, context):
        super().__init__()
        self.causal = causal
        self.embedding = nn.Embedding(T.vocab_size, width, padding_idx=T.PAD)
        self.position = nn.Parameter(torch.randn(context, width) * 0.02)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                width,
                heads,
                2 * width,
                dropout=0.0,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            for _ in range(layers)
        )
        self.tags = nn.Linear(width, 5)

    def forward(self, x):
        n = x.size(1)
        if n > len(self.position):
            raise ValueError("prompt exceeds reader context")
        mask = (
            torch.ones(n, n, dtype=torch.bool, device=x.device).triu(1) if self.causal else None
        )
        z = self.embedding(x) + self.position[:n]
        for block in self.blocks:
            z = block(z, src_mask=mask, src_key_padding_mask=x == T.PAD)
        return self.tags(z)


def tagged(row, view):
    if row.split != "train" or not 0 <= view < 9:
        raise ValueError("training views only")
    ids, target = tagged_operands(row.coefficient, row.degree, row.offset, view)
    if len(ids) != len(prompt_ids(row.prompt)):
        raise ValueError("view length changed")
    return ids, target


def tagged_operands(a, n, b, view):
    """Construct a labeled prompt without computing or receiving a derivative."""
    v = ("x", "t", "y")[view // 3]
    coeff = [(A, a)]
    power = [(VARIABLE, v), (OTHER, "**"), (N, n)]
    offset = [(B, b)]
    term = power + [(OTHER, "*")] + coeff if view % 3 == 2 else coeff + [(OTHER, "*")] + power
    parts = offset + [(OTHER, "+")] + term if view % 3 == 1 else term + [(OTHER, "+")] + offset
    text = "diff " + "".join(s for _, s in parts)
    ids = prompt_ids(text)
    target = (
        [OTHER] * (1 + len(T.encode("diff ")))
        + [role for role, s in parts for _ in T.encode(s)]
        + [OTHER]
    )
    if len(ids) != len(target):
        raise ValueError("unaligned role labels")
    return torch.tensor(ids), torch.tensor(target)


def pad(values, padding=T.PAD):
    return torch.nn.utils.rnn.pad_sequence(values, batch_first=True, padding_value=padding)


class ReaderStudy:
    def __init__(self, rows, metadata):
        self.metadata = metadata
        self.variants = 9 if metadata["method"].endswith("_varied") else 1
        train = [r for r in rows if r.split == "train"]
        valid = [r for r in rows if r.split == "validation"]
        x, y = zip(*(tagged(r, i) for r in train for i in range(self.variants)))
        self.x, self.y = pad(x), pad(y, -100)
        self.vx = pad([torch.tensor(prompt_ids(r.prompt)) for r in valid])
        self.vy = pad([torch.tensor(role_targets(r)) for r in valid], -100)
        self.count = len(train)

    def sample(self, step, cfg, log):
        epoch, batch = divmod(step - 1, self.count // cfg.batch)
        idx = torch.randperm(
            self.count, generator=torch.Generator().manual_seed(cfg.seed + epoch)
        )
        idx = idx[batch * cfg.batch : (batch + 1) * cfg.batch]
        for i in idx.tolist():
            log["exposure"][str(i)] = log["exposure"].get(str(i), 0) + 1
        return idx * self.variants + (idx + epoch) % self.variants

    def loss(self, model, idx):
        labels = self.y[idx]
        loss = F.cross_entropy(model(self.x[idx]).transpose(1, 2), labels)
        return loss, int((labels != -100).sum())

    def validate(self, model):
        logits = model(self.vx)
        ok = (logits.argmax(-1) == self.vy) | (self.vy == -100)
        return {
            "loss": float(F.cross_entropy(logits.transpose(1, 2), self.vy)),
            "complete_tags": float(ok.all(1).double().mean()),
        }


@torch.no_grad()
def read_prompts(model, prompts):
    if not isinstance(model, Reader):
        raise TypeError("expected a trained token reader")
    ids = [torch.tensor(prompt_ids(p)) for p in prompts]
    labels = model(pad(ids)).argmax(-1).tolist()
    return [read_fields(x.tolist(), y[: len(x)]) for x, y in zip(ids, labels)]


def build(method, plan):
    if method in plan["arithmetic"]:
        return ArithmeticUnits().double()
    if method in plan["readers"]:
        return Reader(method.startswith("causal"), **plan["parser"])
    raise ValueError("unknown intervention")


def restore(path):
    state = load(path)
    log = state.get("log", state)
    task = log["meta"]["task"]
    plan = configuration()
    if (
        task["config_sha256"] != sha(plan)
        or task["tokenizer"] != T.VERSION
        or task["sha256"] != fingerprint(public_rows())
    ):
        raise ValueError("incompatible intervention")
    model = build(task["method"], plan)
    model.load_state_dict(state["model"])
    return model.eval(), log


def train_one(directory, method, seed, plan):
    rows = public_rows()
    spec = {
        "method": method,
        "tokenizer": T.VERSION,
        "seed": seed,
        "sha256": fingerprint(rows),
        "config_sha256": sha(plan),
    }
    if method in plan["arithmetic"]:
        task = SignedStudy(rows, spec)
        budget = primary_config()["numeric"]
    else:
        task = ReaderStudy(rows, spec)
        budget = plan["training"]

    def factory():
        model = build(method, plan)
        spec["initial_sha256"] = digest_weights(model)
        return model

    cfg = Settings(seed=seed, **budget)
    path = directory / f"{method}-{seed}"
    return fit_and_reload(factory, task, cfg, path, restore)


def fit_and_reload(factory, task, cfg, path, loader):
    log = fit(factory, task, cfg, path)
    if (
        set(log["exposure"].values()) != {cfg.steps * cfg.batch // 324}
        or len(log["exposure"]) != 324
    ):
        raise ValueError("unmatched intervention exposure")
    assets = {}
    for label, step in (("last", log["step"]), ("best", log["best_step"])):
        file = path / (label + ".pt")
        model, record = loader(file)
        with torch.no_grad():
            if (
                record["step"] != step
                or task.validate(model) != log["history"][step - 1]["validation"]
            ):
                raise ValueError("intervention reload mismatch")
        assets[label] = {"weights_sha256": digest_weights(model), "file_sha256": file_sha(file)}
    record = {
        "meta": log["meta"],
        "tokens": log["tokens"],
        "seconds": log["seconds"],
        "checkpoints": assets,
        "validation": log["history"][-1]["validation"],
    }
    write(path / "fit.json", record)
    return record


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--group", choices=["arithmetic", "readers"], required=True)
    p.add_argument("--seeds", type=int, nargs="+")
    args = p.parse_args()
    plan = configuration()
    primary = json.loads(Path("results/v05/training.json").read_text())["runs"]
    torch.set_num_threads(1)
    for seed in args.seeds or plan["seeds"]:
        if seed not in plan["seeds"]:
            p.error("unregistered seed")
        records = []
        for method in plan[args.group]:
            result = train_one(args.directory, method, seed, plan)
            records.append(result)
            print(method, seed, round(result["seconds"], 3), flush=True)
        starts = {r["meta"]["task"]["initial_sha256"] for r in records}
        if len(starts) != 1 or len({r["tokens"] for r in records}) != 1:
            raise ValueError("unmatched initialization or supervision")
        if args.group == "arithmetic" and starts != {primary[f"nmu-{seed}"]["initial_sha256"]}:
            raise ValueError("initial conditions differ from original arithmetic fits")


if __name__ == "__main__":
    main()
