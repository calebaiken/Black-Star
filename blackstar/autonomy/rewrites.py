"""A bounded target-directed extension of the AXIOM rewrite graph. Local trusted API."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from ..composition.derivations import RULES as EXPANSIONS
from ..composition.derivations import Attempt, _change, at, context, moves
from ..composition.expressions import Expr, Invalid, Op, Unsupported, parse
from ..sentinel_v3 import Context, Step, verify_step
from .calculus import Obligation, Undefined, request

RULES = (
    *EXPANSIONS,
    "commute",
    "left_group",
    "right_group",
    "collect_square",
    "factor_left",
    "factor_right",
    "cancel_divisor",
)
COMMUTATIVE = (Op.ADD, Op.MUL)


@dataclass(frozen=True)
class Term:
    tree: Expr
    over: str | None = None

    def render(self):
        text = self.tree.render()
        return f"({text})/{self.over}" if self.over else text


@dataclass(frozen=True)
class Proposal:
    rule: str
    address: tuple[int, ...]
    result: Term


@dataclass(frozen=True)
class Goal:
    start: Term
    target: Term
    context: Context

    @classmethod
    def read(cls, source, target, assumption):
        if type(source) is not str or type(target) is not str:
            raise Invalid("expected two bounded expression strings")
        if assumption not in ("real", "nonzero", "positive"):
            raise Unsupported("unsupported assumption")
        q = request(source, "real" if assumption == "real" else "nonzero")
        start = Term(q.expression, q.variable if q.divide else None)
        end = parse(target)
        domain = context(start.tree, assumption)
        if end.variables != start.tree.variables:
            raise Unsupported("identity requires the same single variable")
        context(end, assumption)
        return cls(start, Term(end), domain)


def _extra(node):
    if not node.children:
        return
    a, b = node.children
    op = node.op
    if op in COMMUTATIVE:
        if a != b:
            yield "commute", Expr.combine(op, b, a)
        if a.op == op:
            x, y = a.children
            yield "right_group", Expr.combine(op, x, Expr.combine(op, y, b))
        if b.op == op:
            x, y = b.children
            yield "left_group", Expr.combine(op, Expr.combine(op, a, x), y)
    if op == Op.MUL and a == b and a.op != Op.NUMBER:
        yield "collect_square", Expr.combine(Op.POWER, a, Expr.number(2))
    if op in (Op.ADD, Op.SUB) and a.op == b.op == Op.MUL:
        x, y = a.children
        w, z = b.children
        if x == w:
            yield "factor_left", Expr.combine(Op.MUL, x, Expr.combine(op, y, z))
        if y == z:
            yield "factor_right", Expr.combine(Op.MUL, Expr.combine(op, x, w), y)


def proposals(term):
    """Enumerate legal syntactic neighbors with their exact provenance. No scoring here."""
    candidates = [
        Proposal(m.rule, m.address, Term(m.result, term.over)) for m in moves(term.tree)
    ]

    def visit(node, path):
        try:
            for name, expr in _extra(node):
                try:
                    result = _change(term.tree, path, expr)
                    candidates.append(Proposal(name, path, Term(result, term.over)))
                except Unsupported:
                    continue
        except Unsupported:
            pass
        for i, c in enumerate(node.children):
            visit(c, (*path, i))

    visit(term.tree, ())
    if term.over and term.tree.op == Op.MUL:
        for i, child in enumerate(term.tree.children):
            if child == Expr.variable(term.over):
                candidates.append(
                    Proposal("cancel_divisor", (), Term(term.tree.children[1 - i]))
                )
                break
    return tuple(
        p for p in candidates if p.result.tree.size <= 31 and len(p.result.render()) <= 192
    )


def verify(term, proposal, domain):
    """Provenance and mathematical validity are independent gates."""
    if not isinstance(term, Term) or not isinstance(proposal, Proposal):
        raise TypeError("expected a typed rewrite")
    try:
        at(term.tree, proposal.address)
        legal = proposal in proposals(term)
    except (Unsupported, Invalid):
        legal = False
    if term.over and term.over not in domain.nonzero + domain.positive:
        legal = False
    step = Step(
        term.render(),
        proposal.result.render(),
        "identity",
        f"axiom-goal-1 {proposal.rule} at {proposal.address}",
    )
    return Attempt(proposal.rule, proposal.address, step, legal, verify_step(step, domain))


def parse_goal(source, target, assumption):
    try:
        return Goal.read(source, target, assumption), None
    except (Invalid, Unsupported, Obligation, Undefined) as exc:
        status = {
            Invalid: "MALFORMED",
            Unsupported: "UNSUPPORTED",
            Obligation: "ASSUMPTION_DEPENDENT",
            Undefined: "DOMAIN_VIOLATION",
        }[type(exc)]
        return None, {
            "outcome": status,
            "obligations": [str(exc)],
            "path": [],
            "attempts": [],
            "nodes": 0,
            "calls": 0,
            "candidates": 0,
        }


def record(attempt):
    return {
        "rule": attempt.rule,
        "address": list(attempt.address),
        "legal": attempt.legal,
        "step": asdict(attempt.step),
        "report": attempt.report.to_dict(),
    }
