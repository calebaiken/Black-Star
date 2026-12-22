"""Decode unmarked prompts before looking at any transformed tree or role labels."""

import torch

from ..composition.algebra_score import _grade
from ..composition.expressions import Unsupported
from ..composition.locality_score import grade as reading_scores
from ..composition.physics_data import decode_array
from ..composition.readers import copy_roles, encode, scope
from ..generalization.interfaces import Query, verdict
from ..generalization.partition import sha
from ..nano import prompt_ids
from ..sentinel_v3.types import Outcome
from . import codes
from .diagnostics import LinearProbes
from .training import backbone
from .tree_rules import exact, render
from .trees import context, counts, switches, targets, view
from .trees_data import masked


def sections(plan, system, rows):
    return {"views": 1, "strata": [sha(masked(row["prompt"])) for row in rows]}


def controls(system):
    return ("exact",)


def questions(system):
    return "joint", True, ["operands", "shift", "product", "verified"]


def decode(prompt, tags=None):
    """None means the explicitly requested structural control. No prediction fallback."""
    state = scope(prompt)
    if state != "admitted":
        return {"status": state, "text": None}
    try:
        reading = exact(prompt) if tags is None else copy_roles(prompt, tags)
    except Unsupported:
        return {"status": "unsupported", "text": None}
    text = render(reading)
    return {
        **reading.record(),
        "text": text,
        "status": "decoded" if text else "decode_failure" if reading.complete else "abstain",
    }


@torch.no_grad()
def infer(plan, stage, system, rows, model, control):
    prompts = [r["prompt"] for r in rows]
    if control == "exact":
        return {"answers": [decode(p) for p in prompts]}
    if control is not None or model is None:
        raise ValueError("unknown or missing reader")
    source = encode(prompts, "tree")
    chosen = backbone(model)(*source).argmax(-1).tolist()
    return {
        "answers": [
            decode(p, row[: len(prompt_ids(p))]) for p, row in zip(prompts, chosen, strict=True)
        ],
        "codes": codes.encode(view, model, plan["systems"][system], context(source), None),
    }


def assess(prompt, response, reference, control):
    scores = reading_scores(response, reference)
    if control:
        scores.pop("tags")
    decision = verdict(Query(prompt, "real"), response["text"])
    approved = decision == Outcome.VERIFIED
    contradicted = decision == Outcome.CONTRADICTED
    state, _ = _grade(reference, {"name": reference["fields"]["variable"]}, response)
    valid = state == "equivalent"
    decoded = response["text"] is not None
    return {
        **scores,
        "decode_failure": state == "decode_failure",
        "ungradable": state in ("malformed", "unsupported_answer"),
        "equivalent": valid,
        "wrong": state == "wrong",
        "sentinel_verified": approved,
        "sentinel_contradicted": contradicted,
        "sentinel_unresolved": decoded and not (approved or contradicted),
        "no_output": not decoded,
        "disagreement": (approved and state == "wrong") or (contradicted and valid),
        "verified": approved and valid,
    }


class Grader:
    @torch.no_grad()
    def __init__(self, run, system, model, control):
        self.model, self.control = model, control
        self.spec = run.plan["systems"][system]
        if not control:
            train = run.datasets[system][0]
            self.probes = LinearProbes(
                view(backbone(model))(*context(train.inputs)), train.bits
            )

    @torch.no_grad()
    def grade(self, rows, reference, raw):
        score = [
            assess(row["prompt"], r, ref, self.control)
            for row, r, ref in zip(rows, raw["answers"], reference, strict=True)
        ]
        metrics = {
            k: torch.tensor([r[k] for r in score], dtype=torch.float64) for k in score[0]
        }
        if self.control:
            return metrics, {}
        source = context(encode([r["prompt"] for r in rows], "tree"))
        future, y = targets(reference)
        aux, info = codes.evaluate(
            view, self.model, self.spec, raw["codes"], source, counts(*source), future, y
        )
        metrics.update(aux)
        metrics.update(
            self.probes.measure(decode_array(raw["codes"]["current"]), switches(reference))
        )
        return metrics, info
