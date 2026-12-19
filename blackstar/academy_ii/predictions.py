"""Prompt-only inference. No evaluation rows, target strings or verifiers as model inputs."""

from dataclasses import asdict, dataclass
from fractions import Fraction

import sympy as sp
import torch

from ..generalization.arithmetic import compute
from ..generalization.followup import read_prompts
from ..generalization.inference import chunks
from ..generalization.interfaces import (
    Fields,
    Query,
    emit,
    exact_arithmetic,
    exact_parse,
    symbolic,
)
from ..language import greedy_tokens
from ..nano import T
from ..sentinel import ONE, parse
from .components import OPERATIONS, READERS
from .problems import LIMIT


@dataclass(frozen=True)
class Answer:
    text: str | None
    failure: str | None = None
    fields: Fields | None = None
    raw: list[float] | None = None

    def record(self):
        entry = asdict(self)
        if self.fields is not None:
            entry["fields"] = {
                k: str(v) if v is not None else None for k, v in entry["fields"].items()
            }
        return {k: v for k, v in entry.items() if v is not None}

    @classmethod
    def from_record(cls, entry):
        fields = entry.get("fields")
        if fields is not None:
            fields = Fields(
                *(
                    Fraction(fields[k]) if fields[k] is not None else None
                    for k in ("coefficient", "degree", "offset")
                ),
                fields["variable"],
            )
        return cls(entry.get("text"), entry.get("failure"), fields, entry.get("raw"))


def decode_tail(ids):
    if ids is None:
        return Answer(None, "unterminated")
    try:
        return Answer(T.decode(ids))
    except ValueError:
        return Answer(None, "invalid")


@torch.no_grad()
def generate(model, prompts):
    answers = []
    for group in chunks(prompts):
        answers.extend(decode_tail(ids) for ids in greedy_tokens(model, group, LIMIT))
    return answers


def oracle(prompt):
    """External symbolic control reconstructed without the stored reference."""
    if prompt.startswith("diff "):
        return symbolic(Query(prompt, "real"))
    if prompt.startswith("solve "):
        left, right = prompt[6:].split("=")
        symbols = {"x": ONE, "y": ONE, "z": ONE}
        residual = parse(left, symbols).value - parse(right, symbols).value
        (_, value) = sp.solve_linear(residual)
        return str(value)
    if prompt.startswith("integrate ") and prompt.endswith(" C=0"):
        source = parse(prompt[10:-4], {"x": ONE}).value
        x = sp.Symbol("x")
        antiderivative = sp.integrate(source, x)
        return "+".join(
            emit(Fraction(int(c.p), int(c.q)), n, "x")
            for (n,), c in sp.Poly(antiderivative, x).terms()
        )
    return str(parse(prompt, {}).value)


def features(fields, product):
    a, n = float(fields.coefficient) / 128, float(fields.degree) / 4
    return [1.0, a, n, a * n] if product else [1.0, a, n]


def fit_controls(training):
    """Only the explicitly marked positive control gets a multiplied feature."""
    if not training or any(r.split != "train" for r in training):
        raise ValueError("training examples only")
    powers = [r for r in training if r.family == "power"]
    x = [exact_parse(Query(r.prompt, "real")) for r in powers]
    y = [exact_parse(Query("diff " + r.answer, "real")) for r in powers]
    outputs = torch.tensor(
        [[float(f.coefficient) / 512, float(f.degree) / 4] for f in y], dtype=torch.float32
    )
    result = {}
    for name, product in [("affine", False), ("product", True)]:
        design = torch.tensor([features(f, product) for f in x], dtype=torch.float32)
        if int(torch.linalg.matrix_rank(design)) != design.shape[1]:
            raise ValueError("rank-deficient structured control")
        result[name] = torch.linalg.lstsq(design, outputs, driver="gels").solution.tolist()
    return result


def structured(fields, weight, product):
    result = []
    matrix = torch.tensor(weight, dtype=torch.float32)
    for f in fields:
        if not f.complete:
            result.append(Answer(None, "abstain", f))
            continue
        raw = (
            torch.tensor(features(f, product)) @ matrix * torch.tensor([512.0, 4.0])
        ).tolist()
        result.append(Answer(emit(round(raw[0]), round(raw[1]), f.variable), fields=f, raw=raw))
    return result


@torch.no_grad()
def modular(prompts, models, controls):
    """Evaluate all nine parsing/arithmetic crossings with explicit fixed routing."""
    if not all(p.startswith("diff ") for p in prompts):
        raise ValueError("derivative requests only")
    readers = {"parsed": [exact_parse(Query(p, "real")) for p in prompts]}
    for name in READERS:
        readers[name] = [
            f for group in chunks(prompts) for f in read_prompts(models[name], group)
        ]
    result = {}
    for reader, fields in readers.items():
        result[f"{reader}_exact"] = [
            Answer(exact_arithmetic(f), fields=f) if f.complete else Answer(None, "abstain", f)
            for f in fields
        ]
        for op in OPERATIONS:
            result[f"{reader}_{op}"] = [
                Answer(text, None if text is not None else "abstain", f, raw)
                for f, (raw, text) in zip(fields, compute(models[op], fields), strict=True)
            ]
    for name, weights in controls.items():
        result[name] = structured(readers["parsed"], weights, name == "product")
    return result
