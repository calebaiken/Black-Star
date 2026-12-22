"""Train-only adapters for paired practice, token roles, trees and independent units."""

from collections import Counter

import torch
from torch.nn import functional as F

from ..generalization.followup import pad
from ..generalization.partition import sha
from ..language import build as decoder
from ..language import greedy_tokens, losses
from ..nano import T, prompt_ids
from ..training import Settings
from .arithmetic import CONDITIONS, HEAD, SingleUnit, controls, intervention
from .readers import build_reader, encode


def names(plan):
    if {k: tuple(v) for k, v in plan["primitive"].items()} != CONDITIONS or plan[
        "reader_variants"
    ] != ["raw", "masked", "tree"]:
        raise ValueError("unregistered study grid")
    return (
        [f"masked_{k}" for k in plan["orders"]]
        + [f"small_{k}" for k in plan["orders"]]
        + ["raw_shuffle", "tree_shuffle"]
        + [
            f"{head}_{method}"
            for head, conditions in CONDITIONS.items()
            for method in conditions
        ]
    )


def build(plan, name):
    kind, method = name.split("_")
    if kind in HEAD:
        return SingleUnit(kind, method)
    if kind == "small":
        return decoder({"model": "small", "shape": plan["decoder"]})
    return build_reader(plan, kind)


def fixed(development):
    return controls(development["units"]["train"])


def _encode(rows, kind):
    views = [r["views"][0] for r in rows]
    prompts = [view["prompt"] for view in views]
    if kind == "small":
        inputs, labels = [], []
        for view in views:
            prefix = prompt_ids(view["prompt"])
            answer = T.encode(view["answer"]) + [T.EOS]
            inputs.append(torch.tensor((prefix + answer)[:-1]))
            labels.append(torch.tensor([-100] * (len(prefix) - 1) + answer))
        return (pad(inputs),), pad(labels, -100)
    return encode(prompts, kind), pad([torch.tensor(v["tags"]) for v in views], -100)


def _read_loss(logits, labels):
    return F.cross_entropy(logits.transpose(1, 2), labels)


class TextTask:
    """One fully specified bank per condition. The final practice rows are identical."""

    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        self.kind, order = name.split("_")
        rows = development["algebra"]
        self.bank = banks[order]
        self.cfg = Settings(
            seed=seed,
            lr=plan["rates"]["decoder" if self.kind == "small" else "reader"],
            **_options(plan, stage, False),
        )
        self.milestones = {
            "before": self.cfg.steps - (3 if stage == "smoke" else plan["practice_steps"]),
            "last": self.cfg.steps,
        }
        self.train, self.labels = _encode(rows["train"], self.kind)
        self.supervised = (self.labels != -100).sum(1).tolist()
        self.validation = _encode(rows["validation"], self.kind)
        self.valid = rows["validation"]
        self.limit = plan["decode_limit"]
        self.families = plan["families"]
        self.extra = {
            "tokenizer": T.VERSION,
            "order": order,
            "practice_sha256": sha(self.bank[self.milestones["before"] :]),
            "family": {},
        }
        for family in self.families:
            groups = [
                (i, batch)
                for i, batch in enumerate(self.bank, 1)
                if rows["train"][batch[0]]["family"] == family
            ]
            if not groups or any(
                rows["train"][i]["family"] != family for _, batch in groups for i in batch
            ):
                raise ValueError("expected homogeneous family batches")
            self.extra["family"][family] = {
                "within_sha256": sha([batch for _, batch in groups]),
                "pre_lag": self.milestones["before"]
                - max(i for i, _ in groups if i <= self.milestones["before"]),
                "final_lag": self.cfg.steps - groups[-1][0],
                "tokens": sum(self.supervised[i] for _, batch in groups for i in batch),
            }

    def loss(self, model, indices, step):
        labels = self.labels[indices]
        if self.kind == "small":
            length = int((labels != -100).any(0).nonzero()[-1, 0]) + 1
            pair = self.train[0][indices, :length], labels[:, :length]
            loss = losses(model, pair).mean()
        else:
            logits = model(*(x[indices] for x in self.train))
            loss = _read_loss(logits, labels)
        return loss, int((labels != -100).sum())

    def validate(self, model):
        features, labels = self.validation
        if self.kind == "small":
            loss = losses(model, (features[0], labels)).mean()
            views = [r["views"][0] for r in self.valid]
            seqs = greedy_tokens(model, [r["prompt"] for r in views], self.limit)
            correct = [ids == T.encode(v["answer"]) for ids, v in zip(seqs, views, strict=True)]
        else:
            logits = model(*features)
            loss = _read_loss(logits, labels)
            correct = ((logits.argmax(-1) == labels) | (labels == -100)).all(1).tolist()
        record = {"loss": loss.item()}
        for family in self.families:
            items = [
                hit
                for hit, row in zip(correct, self.valid, strict=True)
                if row["family"] == family
            ]
            record[family] = sum(items) / len(items)
        return record


def _options(plan, stage, primitive):
    opts = plan["training"].copy()
    if primitive:
        opts.update(steps=plan["arithmetic_steps"])
    if stage == "smoke":
        opts.update(steps=plan["stages"][stage]["steps"], validate_every=3)
    return opts


def _xy(rows, j):
    return (
        torch.tensor([r["x"] for r in rows], dtype=torch.float32),
        torch.tensor([r["y"][j] for r in rows], dtype=torch.float32),
    )


class UnitTask:
    def __init__(self, plan, stage, name, seed, development, banks, prefixes):
        head, condition = name.split("_")
        self.cfg = Settings(seed=seed, lr=plan["rates"]["units"], **_options(plan, stage, True))
        self.bank = banks["arithmetic"]
        self.milestones = {"last": self.cfg.steps}
        rows = development["units"]
        j = HEAD[head]
        x, self.y = _xy(rows["train"], j)
        self.x = intervention(x, condition)
        self.validation = _xy(rows["validation"], j)
        self.scale = (500, 6)[j]
        self.supervised = [1] * len(x)
        self.extra = {"scale": self.scale, "distinct_inputs": len(self.x.unique(dim=0))}

    def loss(self, model, indices, step):
        error = (model(self.x[indices]) - self.y[indices]) / self.scale
        penalty = 0.005 * min(1.0, max(0.0, 2 * step / self.cfg.steps - 0.5))
        return error.square().mean() + penalty * model.penalty(), len(indices)

    @staticmethod
    def project(model):
        model.project()

    def validate(self, model):
        x, y = self.validation
        delta = model(x) - y
        return {
            "loss": (delta / self.scale).square().mean().item(),
            "mae": delta.abs().mean().item(),
        }


def task(plan, stage, name, *args):
    kind = UnitTask if name.split("_")[0] in HEAD else TextTask
    return kind(plan, stage, name, *args)


def audit(stage, fits, plan):
    for seed in plan["stages"][stage]["seeds"]:
        by_name = {r["name"]: r for r in fits if r["seed"] == seed}
        for group in (
            [f"small_{k}" for k in plan["orders"]],
            [f"masked_{k}" for k in plan["orders"]] + ["raw_shuffle"],
            [k for k in by_name if k.split("_")[0] in HEAD],
        ):
            for key in (
                "initial_sha256",
                "exposure_sha256",
                "labels",
                "rates_sha256",
                "batch_multiset_sha256",
            ):
                if len({by_name[k][key] for k in group}) != 1:
                    raise ValueError("unpaired initialization or budget")
        text = [r["extra"] for r in by_name.values() if "family" in r["extra"]]
        if len({r["practice_sha256"] for r in text}) != 1:
            raise ValueError("different final practice")
        for family in plan["families"]:
            details = [r["family"][family] for r in text]
            if len({(r["within_sha256"], r["final_lag"]) for r in details}) != 1:
                raise ValueError("different final lag or within-family order")
        for k in plan["orders"]:
            if by_name["small_" + k]["order_sha256"] != by_name["masked_" + k]["order_sha256"]:
                raise ValueError("different decoder and reader order")
        reader = [r for k, r in by_name.items() if k.endswith("_shuffle") and "small" not in k]
        if len(Counter((r["labels"], r["order_sha256"]) for r in reader)) != 1:
            raise ValueError("different structural reader budget")
