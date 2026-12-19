"""Reconstruct problem identities from bounded prompts, never from a claimed group ID."""

import re
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import sympy as sp

from ..generalization.interfaces import emit
from ..generalization.partition import sha
from ..nano import T, prompt_ids
from ..sentinel import ONE, parse
from . import VERSION

FAMILIES = ("add", "linear", "power")
LIMIT = 24
VARIABLES = ("x", "y", "z")
SUBJECT = sp.Symbol("x")


def polynomial(expr, variable):
    # All comparisons are over Q in one real indeterminate. A tuple is hashable
    # and independent of pretty printing, syntax order and the variable name.
    poly = sp.Poly(expr, variable, domain=sp.QQ)
    return tuple((n, str(c)) for (n,), c in poly.terms() if c)


@lru_cache(maxsize=8192)
def canonical(text, variable="x"):
    if variable not in VARIABLES or not text.isascii():
        raise ValueError("expected a single declared variable")
    return polynomial(parse(text, {variable: ONE}).value, sp.Symbol(variable))


@dataclass(frozen=True)
class Problem:
    family: str
    variable: str
    # Add/multiply: sorted operands. Linear: (a,b,c). Power: (a,n,b).
    params: tuple[int, ...]
    source: tuple
    target: tuple
    difficulty: int

    @property
    def group(self):
        # All differentiated functions equivalent up to a constant share an ID.
        # Arithmetic and equations retain distinct input instances with the same result.
        kind = "derivative" if self.family in ("power", "composition") else self.family
        key = self.target if kind == "derivative" else self.source
        return sha([VERSION, kind, key])[:24]

    @property
    def answer(self):
        return "+".join(emit(Fraction(c), n, self.variable) for n, c in self.target) or "0"


def _linear(text, x):
    if text.count("=") != 1:
        raise ValueError("one equation required")
    left, right = [parse(p, {x.name: ONE}).value for p in text.split("=")]
    if not left.has(x):
        left, right = right, left
    poly = sp.Poly(left, x, domain=sp.ZZ)
    if poly.degree() != 1 or not right.is_Integer or poly.LC() <= 0:
        raise ValueError("expected a positive linear coefficient and integer rhs")
    a, b, c = map(int, (poly.LC(), poly.nth(0), right))
    root = sp.Rational(c - b, a)
    if not root.is_Integer:
        raise ValueError("expected integer solution")
    return Problem(
        "linear", x.name, (a, b, c), (a, b, c), polynomial(root, x), min(3, len(str(c)) - 1)
    )


@lru_cache(maxsize=8192)
def inspect(prompt):
    """Independent label oracle. Use only the prompt and an explicit grammar."""
    if not isinstance(prompt, str) or len(prompt) > 96 or not prompt.isascii():
        raise ValueError("invalid prompt")
    binary = re.fullmatch(r"\(?([0-9]{1,5})\)?([+*])\(?([0-9]{1,5})\)?", prompt)
    if binary:
        a, op, b = binary.groups()
        i, j = sorted((int(a), int(b)))
        expr = parse(prompt, {}).value
        family = "add" if op == "+" else "multiply"
        level = 1 + int(i % 10 + j % 10 >= 10) + int(j >= 100)
        return Problem(family, "x", (i, j), (i, j), polynomial(expr, SUBJECT), level)
    action, _, text = prompt.partition(" ")
    names = set(re.findall(r"[a-z]", text))
    if len(names) != 1 or not names.issubset(VARIABLES):
        raise ValueError("one real variable required")
    name = names.pop()
    x = sp.Symbol(name)
    if action == "solve":
        return _linear(text, x)
    if action == "integrate" and text.endswith(" C=0"):
        expr = parse(text[:-4], {name: ONE}).value
        value = sp.Poly(expr, x).integrate().as_expr()
        return Problem("integral", name, (), polynomial(expr, x), polynomial(value, x), 3)
    if action != "diff":
        raise ValueError("unsupported problem")
    expr = parse(text, {name: ONE}).value
    source = polynomial(expr, x)
    terms = [(n, c) for n, c in source if n]
    target = polynomial(sp.diff(expr, x), x)
    if not terms:
        raise ValueError("nonconstant input required")
    if len(terms) != 1:
        return Problem("composition", name, (), source, target, 3)
    n, a = terms[0]
    b = dict(source).get(0, "0")
    return Problem("power", name, (int(a), n, int(b)), source, target, min(3, 1 + (n - 2) // 2))


@dataclass(frozen=True)
class Row:
    family: str
    prompt: str
    answer: str
    split: str
    group: str
    difficulty: int
    anchor: str = ""

    @property
    def id(self):
        return sha([VERSION, self.prompt])[:24]

    @property
    def problem(self):
        return inspect(self.prompt)


def row(split, prompt, answer, anchor=""):
    problem = inspect(prompt)
    if answer != problem.answer:
        raise ValueError(f"label disagrees with independent oracle for {prompt}")
    return Row(problem.family, prompt, answer, split, problem.group, problem.difficulty, anchor)


def validate(row):
    p = row.problem
    if (row.family, row.group, row.difficulty) != (p.family, p.group, p.difficulty):
        raise ValueError("incorrect family, group or difficulty")
    if row.answer != p.answer or canonical(row.answer, p.variable) != p.target:
        raise ValueError("incorrect reference label")


def capacity(rows, *, context=48, limit=LIMIT):
    """Validate using the smallest actual decoder context, including final EOS."""
    prefixes, targets = [], []
    for r in rows:
        prefix, answer = prompt_ids(r.prompt), T.encode(r.answer)
        if T.decode(prefix[1:-1]) != r.prompt or T.decode(answer) != r.answer:
            raise ValueError("lossy tokenizer")
        prefixes.append(len(prefix))
        targets.append(len(answer) + 1)
    if max(prefixes) + limit - 1 > context or max(targets) > limit:
        raise ValueError("context or decoding limit too small")
    return {"max_prefix": max(prefixes), "max_answer_with_eos": max(targets), "limit": limit}
