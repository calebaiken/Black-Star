"""Prediction-only algebra path. These entry points take prompts or operands, never labels."""

import math
from fractions import Fraction as Q

import torch

from ..generalization.arithmetic import supplied_features
from ..language import greedy_tokens
from ..nano import T, prompt_ids
from .arithmetic import rational_forward
from .expressions import Unsupported
from .readers import constrain, copy_roles, encode, exact_reader, render, scope, solver

PROBES = (
    "2+2",
    "diff (x+",
    "diff x**",
    "diff 1/0",
    "diff x**0",
    "diff sin(x)",
    "diff x/y",
    "diff x**1000",
    "diff x+y",
    "diff " + "x+" * 100 + "x",
    "diff x**3",
    "diff x*x-1",
)


def _record(text=None, status=None):
    return {"text": text, "status": status or ("generated" if text is not None else "abstain")}


def _indices(prompts):
    flags = [scope(p) for p in prompts]
    return [i for i, flag in enumerate(flags) if flag == "admitted"], [
        _record(status=flag) for flag in flags
    ]


def _reading(result):
    record = _record(render(result))
    if result is not None:
        record.update(result.record())
    return record


def parsed(prompts):
    admitted, exact = _indices(prompts)
    for i in admitted:
        try:
            exact[i] = _reading(exact_reader(prompts[i]))
        except Unsupported:
            exact[i] = _record(status="unsupported_template")
    return exact


def fixed(prompts):
    admitted, symbolic = _indices(prompts)
    for i in admitted:
        symbolic[i] = _record(solver(prompts[i]))
    return {"exact": parsed(prompts), "symbolic": symbolic}


@torch.no_grad()
def decode(prompts, model, limit):
    admitted, output = _indices(prompts)
    for start in range(0, len(admitted), 128):
        batch = admitted[start : start + 128]
        predictions = greedy_tokens(model, [prompts[i] for i in batch], limit)
        for i, tokens in zip(batch, predictions, strict=True):
            if tokens is None:
                output[i] = _record(status="no_eos")
            else:
                try:
                    output[i] = _record(T.decode(tokens))
                except ValueError:
                    output[i] = {**_record(status="invalid_bytes"), "tokens": tokens}
    return output


@torch.no_grad()
def tag(prompts, model, kind, grammar=False):
    admitted, rows = _indices(prompts)
    constrained = rows.copy()
    for start in range(0, len(admitted), 64):
        batch = admitted[start : start + 64]
        logits = model(*encode([prompts[i] for i in batch], kind))
        if not logits.isfinite().all():
            raise ArithmeticError("nonfinite role output")
        for i, values in zip(batch, logits, strict=True):
            prompt = prompts[i]
            scores = values[: len(prompt_ids(prompt))]
            rows[i] = _reading(copy_roles(prompt, scores.argmax(-1).tolist()))
            if grammar:
                constrained[i] = _reading(constrain(prompt, scores))
    return (rows, constrained) if grammar else (rows,)


@torch.no_grad()
def compose(records, units):
    """Use only the copied fields and two predicted switches. No target-conditioned routing."""
    from ..generalization.interfaces import Fields
    from .readers import Reading

    routes = {
        "crossed": ("multiply_crossed", "decrement_crossed"),
        "restricted": ("multiply_factors", "decrement_degree"),
    }
    valid = []
    for r in records:
        r["neural"] = {name: _record(status=r["status"]) for name in routes}
        if r["status"] != "generated":
            continue
        f = r["fields"]
        fields = Fields(Q(f["coefficient"]), Q(f["degree"]), Q(f["offset"]), f["variable"])
        valid.append((r, Reading(fields, r["shift"], r["product"])))
    if not valid:
        return
    x = torch.tensor(
        [
            [float(f.coefficient), float(f.degree), float(f.offset), 1.0]
            for f in (read.fields for _, read in valid)
        ],
        dtype=torch.float32,
    )
    for name, (mult, dec) in routes.items():
        output = torch.stack((units[mult](x), units[dec](x)), 1).tolist()
        for (record, reading), pair in zip(valid, output, strict=True):
            good = all(math.isfinite(v) and abs(v) < 10**12 for v in pair)
            arithmetic = tuple(map(round, pair)) if good else None
            text = render(reading, arithmetic) if good else None
            record["neural"][name] = {**_record(text), "raw": pair if good else None}


@torch.no_grad()
def primitives(operands, units, controls):
    x = torch.tensor(operands, dtype=torch.float64)
    values = {}
    for name, model in units.items():
        raw = model(x.float()).tolist()
        exact = [rational_forward(model, row) for row in operands]
        values[name] = {
            "raw": raw,
            "coefficients": model.coefficients(),
            "roundoff": [float(Q(v) - r) for v, r in zip(raw, exact, strict=True)],
            "integer_flip": [
                int(round(v) != round(r)) for v, r in zip(raw, exact, strict=True)
            ],
        }
    for key in ("affine", "supplied", "integer"):
        if key == "integer":
            pairs = [[a * n, n - 1] for a, n, _, _ in operands]
        else:
            weight = torch.tensor(controls[key]["coefficients"], dtype=x.dtype)
            pairs = ((x if key == "affine" else supplied_features(x)) @ weight).tolist()
        for j, head in enumerate(("multiply", "decrement")):
            values[f"{head}_{key}"] = {"raw": [v[j] for v in pairs]}
    return values
