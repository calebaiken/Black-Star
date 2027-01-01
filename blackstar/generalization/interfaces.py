"""Inference interfaces. Public queries carry only problem text and domain."""

import ast
import re
from dataclasses import asdict, dataclass
from fractions import Fraction as Q
from functools import lru_cache

import sympy as sp

from ..nano import T, prompt_ids
from ..sentinel_v3 import Context, Outcome, check
from ..sentinel_v3.grammar import Scope, tree

OTHER, A, N, B, VARIABLE = range(5)


@dataclass(frozen=True)
class Query:
    prompt: str
    domain: str

    @property
    def source(self):
        if not self.prompt.startswith("diff "):
            raise ValueError("expected a derivative request")
        return self.prompt[5:]


@dataclass(frozen=True)
class Fields:
    coefficient: Q | None = None
    degree: Q | None = None
    offset: Q | None = None
    variable: str | None = None

    @property
    def complete(self):
        return all(
            v is not None for v in (self.coefficient, self.degree, self.offset, self.variable)
        )


def role_targets(row):
    """Token-level annotations only for canonical development inputs."""
    if row.split not in ("train", "validation"):
        raise ValueError("supervision is restricted to development data")
    parts = [
        (OTHER, "diff "),
        (A, row.coefficient),
        (OTHER, "*"),
        (VARIABLE, row.variable),
        (OTHER, "**"),
        (N, row.degree),
        (OTHER, "+"),
        (B, row.offset),
    ]
    if "".join(v for _, v in parts) != row.prompt:
        raise ValueError("unexpected development syntax")
    labels = [OTHER] + [tag for tag, part in parts for _ in T.encode(part)] + [OTHER]
    if len(labels) != len(prompt_ids(row.prompt)):
        raise ValueError("role alignment mismatch")
    return labels


def read_fields(ids, roles):
    """Copy predicted spans in source order. No formula lookup or fallback parser."""
    if len(ids) != len(roles):
        raise ValueError("one role required per token")

    def read(tag):
        try:
            return T.decode([t for t, r in zip(ids, roles) if r == tag])
        except ValueError:
            return ""

    def number(tag):
        text = read(tag)
        if not re.fullmatch(r"[+-]?[0-9]{1,6}(/[1-9][0-9]?)?", text):
            return None
        return Q(text)

    v = read(VARIABLE)
    return Fields(number(A), number(N), number(B), v if re.fullmatch("[a-z]", v) else None)


@lru_cache(maxsize=4096)
def context(query):
    """The symbolic path discovers the subject from a univariate request."""
    names = {x.id for x in ast.walk(tree(query.source)) if isinstance(x, ast.Name)}
    if len(names) != 1 or query.domain not in ("real", "nonzero", "positive"):
        raise ValueError("expected a single real variable and supported domain")
    name = names.pop()
    kwargs = {} if query.domain == "real" else {query.domain: (name,)}
    return name, Context({name: "1"}, **kwargs)


def expression(query):
    name, ctx = context(query)
    scope = Scope(ctx)
    term = scope.parse(query.source)
    if scope.unresolved(term):
        raise ValueError("unresolved domain obligations")
    return name, scope.variable(name).value, term.value


def terms(expr, x):
    result = []
    for term in sp.Add.make_args(sp.expand(expr)):
        c, n = term.as_coeff_exponent(x)
        if not c.is_Rational or not n.is_Rational:
            raise ValueError("expected rational power series")
        result.append((Q(int(n.p), int(n.q)), Q(int(c.p), int(c.q))))
    return sorted(result, reverse=True)


def exact_parse(query):
    """Control with full symbolic normalization, restricted to a single nonconstant term."""
    v, x, expr = expression(query)
    items = dict(terms(expr, x))
    b = items.pop(Q(0), Q(0))
    if len(items) != 1:
        return Fields()
    n, a = items.popitem()
    return Fields(a, n, b, v)


def emit(c, n, v):
    if n == 0:
        return str(c)
    exponent = str(n) if n > 0 and n.denominator == 1 else f"({n})"
    return f"{c}*{v}**{exponent}"


def exact_arithmetic(fields):
    if not fields.complete:
        return None
    return emit(fields.coefficient * fields.degree, fields.degree - 1, fields.variable)


def differentiate_exact(query):
    """Exact term-by-term differentiation of the source power series.

    Expands the source expression, differentiates each term c*x**n -> c*n*x**(n-1),
    and re-emits the combined answer. Unlike exact_parse (single-term only), this
    handles multi-term polynomials, products, compositions and nested powers.
    """
    from fractions import Fraction as Q

    import sympy as sp

    name, x, expr = expression(query)
    expr = sp.expand(expr)
    diff = sp.diff(expr, x)
    terms = []
    for term in sp.Add.make_args(diff):
        c, n = term.as_coeff_exponent(x)
        if not c.is_Rational or not n.is_Rational:
            return None
        terms.append((Q(int(n.p), int(n.q)), Q(int(c.p), int(c.q))))
    terms = [(n, c) for n, c in terms if c != 0]
    if not terms:
        return "0"
    return "+".join(emit(c, n, name) for n, c in sorted(terms, reverse=True)).replace("+-", "-")


def differentiate_terms_exact(query):
    """Hybrid per-term exact differentiation for multi-term expressions.

    Splits the source at additive boundaries, applies exact_arithmetic to each
    single term (reusing the same field extraction as H_product / E_exact_arithmetic),
    and recombines the per-term derivatives.  This is the bridge between the
    single-term arithmetic methods (which parse one term perfectly) and full
    symbolic differentiation (which expands and differentiates everything).
    """
    import sympy as sp

    _name, x, expr = expression(query)
    expr = sp.expand(expr)
    if expr == 0:
        return "0"
    terms_out = []
    for term in sp.Add.make_args(expr):
        c, n = term.as_coeff_exponent(x)
        if not c.is_Rational or not n.is_Rational:
            return None
        if n == 0:
            continue  # derivative of a constant term is zero
        # Reconstruct a single-term query for this term and run exact arithmetic.
        term_expr = c * x**n
        q = Query(f"diff {term_expr}", query.domain)
        fields = exact_parse(q)
        deriv = exact_arithmetic(fields)
        if deriv is None:
            return None
        terms_out.append((n, deriv))
    if not terms_out:
        return "0"
    # terms_out holds (degree, answer_string); sort by degree descending.
    parts = [ans for _, ans in sorted(terms_out, key=lambda t: t[0], reverse=True)]
    return "+".join(parts).replace("+-", "-")


def symbolic(query):
    """External reference. Differentiate the parsed function with SymPy."""
    name, x, expr = expression(query)
    diff = sp.diff(expr, x)
    return "+".join(emit(c, n, name) for n, c in terms(diff, x)).replace("+-", "-")


def derivative_claim(query, candidate):
    name, ctx = context(query)
    return {
        "check": "derivative",
        "reference": query.source,
        "candidate": candidate,
        "context": asdict(ctx),
        "variable": name,
    }


@lru_cache(maxsize=32768)
def verdict(query, candidate):
    if candidate is None:
        return "NO_OUTPUT"
    return check(derivative_claim(query, candidate)).outcome.value


def hybrid(query, candidates):
    """Only the query and ordered predictions are available. Abstain if all fail."""
    for source, candidate in candidates:
        if verdict(query, candidate) == Outcome.VERIFIED:
            return source, candidate
    return "abstain", None
