"""Inference from Query objects only. The hybrid has no access to reference answers."""

from collections import defaultdict
from dataclasses import dataclass
from itertools import islice

import torch

from ..language import predict
from ..nano import T, prompt_ids
from .arithmetic import METHODS, compute
from .interfaces import (
    Fields,
    differentiate_exact,
    differentiate_terms_exact,
    exact_arithmetic,
    exact_parse,
    hybrid,
    read_fields,
    symbolic,
)
from .schedule import NANO, SMALL

LIMIT = 40
MODULAR = (
    "E_exact_arithmetic",
    *(f"F_{m}" for m in METHODS),
    *(f"G_{m}" for m in METHODS),
    "H_product",
    "I_symbolic",
    "J_hybrid",
)


@dataclass(frozen=True)
class Prediction:
    text: str | None
    fields: Fields | None = None
    raw: list[float] | None = None
    route: str | None = None
    trace_kind: str | None = None
    trace: str | None = None


def chunks(data, size=64):
    iterator = iter(data)
    while group := list(islice(iterator, size)):
        yield group


def split_trace(tail):
    answer = None
    try:
        end = tail.index(T.EOS)
        answer = T.decode(tail[:end])
        start = end + 1
        return answer, T.decode(tail[start : tail.index(T.EOS, start)])
    except ValueError:
        return answer, None


@torch.no_grad()
def decode_trace(model, prompts, kind):
    """Continue greedily after the first EOS, with no teacher-forced answer."""
    groups = defaultdict(list)
    for i, p in enumerate(prompts):
        groups[len(prompt_ids(p))].append(i)
    output = [None] * len(prompts)
    for size, indices in groups.items():
        ids = torch.tensor(
            [prompt_ids(prompts[i]) for i in indices], device=next(model.parameters()).device
        )
        stops = torch.zeros(len(ids), dtype=torch.int, device=ids.device)
        for _ in range(min(LIMIT, len(model.decoder.position) - size + 1)):
            token = model(ids)[:, -1].argmax(-1)
            ids = torch.cat((ids, token[:, None]), 1)
            stops += token == T.EOS
            if (stops >= 2).all():
                break
        for i, tail in zip(indices, ids[:, size:].tolist()):
            answer, trace = split_trace(tail)
            output[i] = Prediction(answer, trace_kind=kind, trace=trace)
    return output


@torch.no_grad()
def decode(model, method, queries):
    if method not in (*NANO, *SMALL):
        raise ValueError("expected a decoder")
    results = []
    for group in chunks(queries):
        prompts = [q.prompt for q in group]
        if method.startswith(("derivation", "intermediate")):
            results.extend(decode_trace(model, prompts, method.split("_")[0]))
            continue
        answers = predict(model, prompts, limit=LIMIT)
        if method not in ("C_scalar", "D_extract"):
            results.extend(Prediction(s) for s in answers)
            continue
        ids = [torch.tensor(prompt_ids(p)) for p in prompts]
        x = torch.nn.utils.rnn.pad_sequence(ids, batch_first=True, padding_value=T.PAD)
        x = x.to(next(model.parameters()).device)
        hidden, _ = model.hidden(x)
        if method == "C_scalar":
            raw = model.aux(hidden[x == T.SEP]) * hidden.new_tensor([1000.0, 12.0])
            results.extend(Prediction(s, raw=w) for s, w in zip(answers, raw.tolist()))
        else:
            tags = model.tagger(hidden).argmax(-1).tolist()
            results.extend(
                Prediction(s, read_fields(z.tolist(), roles[: len(z)]))
                for s, z, roles in zip(answers, ids, tags)
            )
    return results


def modular(queries, d_predictions, models, control, *, diagnostics=False):
    if len(queries) != len(d_predictions) or any(p.fields is None for p in d_predictions):
        raise ValueError("expected learned source tags per query")
    exact = [exact_parse(q) for q in queries]
    parsed = [p.fields for p in d_predictions]
    result = {"E_exact_arithmetic": [Prediction(exact_arithmetic(f), f) for f in parsed]}
    for name, fields in (("F", exact), ("G", parsed)):
        for method in METHODS:
            outputs = compute(models[method], fields)
            result[f"{name}_{method}"] = [
                Prediction(s, f, raw) for (raw, s), f in zip(outputs, fields, strict=True)
            ]
    result["H_product"] = [
        Prediction(s, f, raw)
        for (raw, s), f in zip(compute(control, exact), exact, strict=True)
    ]
    if diagnostics:
        result["H_exact"] = [Prediction(differentiate_exact(q), None) for q in queries]
        result["H_terms"] = [Prediction(differentiate_terms_exact(q), None) for q in queries]
    chosen = []
    for q, d, g, e in zip(
        queries, d_predictions, result["G_nmu"], result["E_exact_arithmetic"], strict=True
    ):
        route, text = hybrid(q, [("D", d.text), ("G_nmu", g.text), ("E", e.text)])
        chosen.append(Prediction(text, route=route))
    result["J_hybrid"] = chosen
    result["I_symbolic"] = [Prediction(symbolic(q)) for q in queries]
    return result
