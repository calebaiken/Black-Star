"""Matched-budget program induction, counterfactual examples and a Small answer decoder."""

import torch

from ..composition.algebra_tasks import _encode
from ..generalization.followup import pad
from ..generalization.partition import sha
from ..language import build as decoder
from ..language import losses
from ..nano import T
from . import pointers
from .design import matched, settings


def names(plan, stage):
    return plan["models"] + [f"pointer{n}" for n in plan["doses"] if n]


def build(plan, name):
    if name == "small":
        return decoder({"model": "small", "shape": plan["small"]})
    variant = "pointer" if name.startswith("pointer") or name in ("strict", "replay") else name
    return pointers.Selector(variant, **plan["tree"])


def fixed(development):
    return {
        "exact": "typed structure and rule library",
        "oracle": "supplied expansion markers",
        "repair": "post-prediction interventions",
    }


def _batch(rows, small, oracle):
    if small:
        prompts = [
            {
                "views": [
                    {
                        "prompt": "diff " + r["views"][0]["text"],
                        "answer": r["annotations"][0]["answer"],
                    }
                ]
            }
            for r in rows
        ]
        return _encode(prompts, "small")
    return pointers.features([r["views"][0] for r in rows], oracle=oracle), pad(
        [torch.tensor(r["annotations"][0]["program"]) for r in rows], -100
    )


def examples(development, dose):
    rows = development["train"].copy()
    replacements = development["replacements"]
    ids = sorted(map(int, replacements))[:dose]
    if len(ids) != dose:
        raise ValueError("invalid joint example count")
    for i in ids:
        rows[i] = replacements[str(i)]
    return rows, ids


class ProgramTask:
    def __init__(self, plan, stage, name, seed, dev, banks, prefixes):
        self.small = name == "small"
        changes = {"lr": plan["small_rate"]} if self.small else {}
        self.cfg = settings(plan, stage, seed, **changes)
        dose = int(name[7:] or "0") if name.startswith("pointer") else 0
        order = {"strict": "strict", "replay": "replay"}.get(name, "mixed")
        self.bank = banks[order]
        rows, ids = examples(dev, dose)
        self.features, self.targets = _batch(rows, self.small, name == "oracle")
        self.validation = _batch(dev["validation"], self.small, name == "oracle")
        self.tiers = {
            tier: [i for i, r in enumerate(dev["validation"]) if r["tier"] == tier]
            for tier in plan["tiers"]
        }
        self.supervised = self.targets.ne(-100).flatten(1).sum(1).tolist()
        boundary = self.cfg.steps - plan["stages"][stage]["practice"]
        self.milestones = {"before": boundary, "last": self.cfg.steps}
        self.extra = {
            "training_rows_sha256": sha(rows),
            "order": order,
            "joint_rows": ids,
            "joint_presentations": sum(i in ids for b in self.bank for i in b),
            "practice_sha256": sha(self.bank[boundary:]),
            "labels": "answer + EOS" if self.small else "address, rule, two derivative edges",
            "tokenizer": T.VERSION if self.small else None,
        }

    def loss(self, model, indices, step):
        labels = self.targets[indices]
        if self.small:
            end = int(labels.ne(-100).any(0).nonzero()[-1, 0]) + 1
            pair = self.features[0][indices, :end], labels[:, :end]
            loss = losses(model, pair).mean()
        else:
            loss = pointers.objective(model(*(x[indices] for x in self.features)), labels)
        return loss, int(labels.ne(-100).sum())

    def validate(self, model):
        inputs, y = self.validation
        if self.small:
            return {"loss": float(losses(model, (inputs[0], y)).mean())}
        logits = model(*inputs)
        correct = pointers.accuracy(logits, y).float()
        return {
            "loss": float(pointers.objective(logits, y)),
            "joint": float(correct.mean()),
            **{k: float(correct[ids].mean()) for k, ids in self.tiers.items()},
        }


task = ProgramTask


def audit(stage, records, plan):
    grid = names(plan, stage)
    matched(records, grid, ["order_sha256", "exposure_sha256", "presentations"])
    matched(records, [m for m in grid if m != "small"], ["labels", "settings"])
    matched(records, [m for m in grid if m.startswith("pointer")], ["initial_sha256"])
    for row in records:
        extra = row["extra"]
        repeats = row["presentations"] // (3 * plan["stages"][stage]["tier"])
        if extra["joint_presentations"] != repeats * len(extra["joint_rows"]):
            raise ValueError("incomplete compositional exposure")
