"""LOGOS readers. Input encoders see prompt text only. No reference fields or answers."""

import itertools
import re
from dataclasses import asdict, dataclass
from fractions import Fraction as Q

import torch
from torch import nn

from ..academy_ii.followup.train import mask
from ..generalization.followup import Reader, pad
from ..generalization.interfaces import OTHER, VARIABLE, A, B, Fields, N, Query, expression
from ..nano import T, prompt_ids
from ..sentinel_v3.types import Refusal
from .expressions import Expr, Invalid, Op, Unsupported, locate, parse


def source(prompt: str) -> str:
    if type(prompt) is not str or not prompt.startswith("diff "):
        raise Invalid("expected diff plus a single expression")
    if len(prompt) > 256 or len(prompt_ids(prompt)) > 64:
        raise Unsupported("reader length limit exceeded")
    return prompt[5:]


def scope(prompt):
    """A syntax gate only. Never return the AST to a token reader."""
    try:
        expr = parse(source(prompt))
    except Invalid:
        return "malformed"
    except Unsupported:
        return "unsupported"
    return "admitted" if len(expr.variables) == 1 else "unsupported"


def _token_indices(src):
    # Only the power sign is a multi-character token in the polynomial vocabulary.
    i = len(prompt_ids("diff ")) - 1
    positions = {}
    for part in re.finditer(r"\*\*|.", src):
        positions[part.start()] = i
        i += 1
    positions[len(src)] = i
    return positions


def _encode_tree(text):
    """Typed nodes and directed edges. No order signal at a commutative operator."""
    src = source(text)
    token = _token_indices(src)
    span = [0] * len(prompt_ids(text))
    kinds = [0]  # all punctuation and operator tokens use a shared non-operand state
    edges = []

    def visit(node):
        index = len(kinds)
        kinds.append(1 + list(Op).index(node.expr.op))
        if node.children:
            for i, child in enumerate(node.children):
                j = visit(child)
                # Aggregate both operands alike for + and *. Separate base and exponent.
                slot = 0 if node.expr.op in (Op.ADD, Op.MUL) else i + 1
                edges.extend(((slot, index, j), (slot + 3, j, index)))
        else:
            for k in range(token[node.start], token[node.end]):
                span[k] = index
        return index

    visit(locate(src))
    return kinds, span, edges


def encode(prompts, reader):
    """Tensors with leading dimension B, padded to the longest member of the batch."""
    if reader in ("raw", "masked"):
        ids = pad([torch.tensor(prompt_ids(t)) for t in prompts])
        return (ids if reader == "raw" else mask(ids, "reader_classes"),)
    if reader != "tree":
        raise ValueError("unknown reader")
    nodes, tokens, edges = zip(*(_encode_tree(t) for t in prompts))
    size = max(map(len, nodes))
    links = torch.zeros(len(nodes), 6, size, size)
    for i, pairs in enumerate(edges):
        if pairs:
            links[i][tuple(zip(*pairs))] = 1
    return (
        pad([torch.tensor(row) for row in nodes], 0),
        pad([torch.tensor(row) for row in tokens], 0),
        torch.tensor([len(row) - 1 for row in tokens]),
        links,
    )


def tree_nodes(embedding, mix, norm, rounds, kinds, links):
    """Shared PR #6 node activations. No spans, tags or special locations."""
    b, n = kinds.shape
    hidden = embedding(kinds)
    for _ in range(rounds):
        incoming = torch.bmm(links.reshape(b, 6 * n, n).to(hidden), hidden)
        grouped = incoming.view(b, 6, n, -1).transpose(1, 2).flatten(2)
        residual = mix(torch.cat([hidden, grouped], -1)).tanh()
        hidden = norm(hidden + residual)
    return hidden


def tree_summary(kinds, hidden):
    """Exact input to the existing route classifier."""
    pool = hidden.masked_fill((kinds == 0).unsqueeze(-1), -torch.inf).amax(1)
    return torch.cat((hidden[:, 1], pool), -1)


class TreeReader(nn.Module):
    """Recurrent message passing on an exact AST. No literal identity or name feature."""

    def __init__(self, width=32, rounds=6):
        super().__init__()
        self.rounds = rounds
        self.input = nn.Embedding(1 + len(Op), width)
        self.mix = nn.Linear(7 * width, width)
        self.norm = nn.LayerNorm(width)
        self.tags = nn.Linear(width, 5)
        self.routes = nn.Linear(2 * width, 10)

    def forward(self, kinds, span, end, links):
        hidden = tree_nodes(self.input, self.mix, self.norm, self.rounds, kinds, links)
        b = kinds.size(0)
        batch = torch.arange(b, device=span.device)
        logits = self.tags(hidden)[batch[:, None], span]
        routes = self.routes(tree_summary(kinds, hidden))
        logits[:, 0], logits[batch, end] = routes.chunk(2, -1)
        return logits


def build_reader(plan, kind):
    if kind in ("raw", "masked"):
        return Reader(False, **plan["reader"])
    if kind == "tree":
        return TreeReader(**plan["tree"])
    raise ValueError("unknown reader")


@dataclass(frozen=True)
class Reading:
    fields: Fields
    shift: int | None
    product: int | None
    tags: tuple[int, ...] = ()

    @property
    def complete(self):
        return self.fields.complete and None not in (self.shift, self.product)

    def record(self):
        return {
            "fields": {
                k: None if v is None else str(v) for k, v in asdict(self.fields).items()
            },
            "shift": self.shift,
            "product": self.product,
            "tags": list(self.tags),
        }


def copy_roles(prompt, tags):
    """Selected digits come from the original prompt. No fallback or syntax repair."""
    ids = prompt_ids(prompt)
    if len(tags) != len(ids) or any(type(t) is not int or t not in range(5) for t in tags):
        raise ValueError("wrong token labels")

    def copied(tag):
        return T.decode([v for v, t in zip(ids[1:-1], tags[1:-1], strict=True) if t == tag])

    def number(tag):
        text = copied(tag)
        if re.fullmatch(r"-?[0-9]{1,6}(/[1-9][0-9]?)?", text):
            return Q(text)
        return None

    def bit(t):
        return t if t in (0, 1) else None

    name = copied(VARIABLE)
    variable = name[0] if re.fullmatch(r"([a-z])\1*", name) else None
    fields = Fields(number(A), number(N), number(B), variable)
    return Reading(fields, bit(tags[0]), bit(tags[-1]), tuple(tags))


def constrain(prompt, logits):
    """Maximize the label score over all six assignments of three signed numeric spans.

    Supply lexical grouping, a variable class and the one-of-each rule. No AST, index
    position, exponent bounds, differentiation result or arithmetic enters the ranking.
    """
    src = source(prompt)
    token = _token_indices(src)
    tags = [OTHER] * len(prompt_ids(prompt))
    if logits.shape != (len(tags), 5) or not logits.isfinite().all():
        raise ValueError("wrong tag score tensor")
    tags[0], tags[-1] = logits[[0, -1], :2].argmax(1).tolist()
    spans = []
    for m in re.finditer(r"-?\d+(?:/\d+)?|[a-z]", src):
        positions = range(token[m.start()], token[m.end()])
        if m[0].isalpha():
            tags[positions.start] = VARIABLE
        else:
            spans.append(positions)
    if len(spans) != 3:
        return None
    values = torch.stack([logits[list(s)].sum(0) for s in spans]).tolist()
    order = max(
        itertools.permutations((A, N, B)),
        key=lambda t: sum(scores[role] for role, scores in zip(t, values, strict=True)),
    )
    for role, positions in zip(order, spans, strict=True):
        for i in positions:
            tags[i] = role
    return copy_roles(prompt, tags)


def _split(node: Expr, op: Op, leaf: Op):
    if node.op is not op:
        raise Unsupported("unexpected operation")
    a, b = node.children
    if op in (Op.ADD, Op.MUL) and b.op is leaf:
        a, b = b, a
    if a.op is not leaf:
        raise Unsupported("missing required operand")
    return a.value, b


def exact_reader(prompt):
    """Match an explicitly supplied library of four factorizations on an ordered tree."""
    root = parse(source(prompt))
    if len(root.variables) != 1:
        raise Unsupported("univariate task required")
    (v,) = root.variables
    product = root.op is Op.MUL and any(x.op is Op.VARIABLE for x in root.children)
    if product:
        _, root = _split(root, Op.MUL, Op.VARIABLE)
    shift = root.op is Op.MUL
    if not shift:
        b, root = _split(root, Op.ADD, Op.NUMBER)
    a, power = _split(root, Op.MUL, Op.NUMBER)
    if power.op is not Op.POWER:
        raise Unsupported("power required")
    x, exponent = power.children
    if shift:
        b, x = _split(x, Op.ADD, Op.NUMBER)
    if x.op is not Op.VARIABLE:
        raise Unsupported("variable base required")
    return Reading(Fields(a, exponent.value, b, v), int(shift), int(product))


def render(reading: Reading, arithmetic=None):
    """Supplied rule library. Either exact operations or the two supplied rounded outputs."""
    if reading is None or not reading.complete:
        return None
    f = reading.fields
    a, n, b, v = f.coefficient, f.degree, f.offset, f.variable
    if n.denominator != 1 or not 2 <= n <= 24:
        return None
    c, d = (a * n, n - 1) if arithmetic is None else arithmetic
    if not 1 <= d <= 24 or abs(c) > 10**9:
        return None
    base = f"({v}+{b})" if reading.shift else v
    prime = f"{c}*{base}**{d}"
    if not reading.product:
        return prime
    value = f"{a}*{base}**{n}" + ("" if reading.shift else f"+{b}")
    return f"{value}+{v}*{prime}"


def solver(prompt):
    """SENTINEL's bounded input grammar, followed by a supplied SymPy derivative."""
    import sympy as sp

    try:
        _, variable, value = expression(Query(prompt, "real"))
        return str(sp.diff(value, variable)).replace(" ", "")
    except (Refusal, ValueError):
        return None
