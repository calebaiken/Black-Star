"""A finite rewrite language and verified search over dimensionless real polynomials.

The optional ranker sees only the current tree and the legal actions at that tree.
It cannot publish an expression or mark it proved. This is a trusted local API.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from fractions import Fraction

from ..sentinel_v3 import Context, Outcome, Report, Step, verify_step
from .expressions import Expr, Invalid, Op, Unsupported, parse

RULES = ("fold", "identity", "self_subtract", "square", "distribute_left", "distribute_right")
SUMS = (Op.ADD, Op.SUB)
OPERATION = "expand products of sums and reduce literal subexpressions"


@dataclass(frozen=True)
class Limits:
    nodes: int = 10
    calls: int = 12

    def __post_init__(self):
        if any(type(n) is not int or not 1 <= n <= 32 for n in (self.nodes, self.calls)):
            raise ValueError("expected positive budgets up to 32")


@dataclass(frozen=True)
class Move:
    rule: str
    address: tuple[int, ...]
    result: Expr


@dataclass(frozen=True)
class State:
    expression: Expr
    path: tuple[int, ...]  # indices in the complete log of verification attempts


@dataclass(frozen=True)
class Attempt:
    rule: str
    address: tuple[int, ...]
    step: Step
    legal: bool
    report: Report

    @property
    def accepted(self):
        return (
            self.legal
            and self.report.outcome == Outcome.VERIFIED
            and not self.report.obligations
        )


@dataclass(frozen=True)
class Result:
    outcome: str
    reason: str
    source: str
    method: str
    context: Context | None
    limits: Limits
    nodes: int
    attempts: tuple[Attempt, ...]
    path: tuple[int, ...] = ()
    result: str | None = None
    obligations: tuple[str, ...] = (OPERATION,)
    candidates: int = 0

    @property
    def calls(self):
        return len(self.attempts)

    def record(self):
        return {
            "task": OPERATION,
            "provenance": "supplied polynomial rewrites, SENTINEL v3 edge checks",
            **asdict(self),
            "calls": self.calls,
            "failures": dict(
                Counter(
                    a.report.outcome.value if a.legal else "ILLEGAL_RULE"
                    for a in self.attempts
                    if not a.accepted
                )
            ),
        }


def at(expr, address):
    """A path is a tuple of 0/1 child indices, starting at the root."""
    if type(address) is not tuple or len(address) > 14:
        raise Invalid("malformed address")
    for slot in address:
        if not expr.children or type(slot) is not int or slot not in (0, 1):
            raise Invalid("missing subtree")
        expr = expr.children[slot]
    return expr


def _change(expr, address, value):
    if not address:
        return value
    parts = list(expr.children)
    slot = address[0]
    parts[slot] = _change(parts[slot], address[1:], value)
    return Expr.combine(expr.op, *parts)


def _num(value: Fraction):
    return Expr.number(value.numerator, value.denominator)


def _local(expr):
    """Ordered legal contractions at one site. No division or cancellation by a symbol."""
    if not expr.children:
        return
    a, b = expr.children
    op = expr.op
    if a.op is Op.NUMBER and b.op is Op.NUMBER:
        if op is Op.ADD:
            v = a.value + b.value
        elif op is Op.SUB:
            v = a.value - b.value
        elif op is Op.MUL:
            v = a.value * b.value
        else:
            v = a.value ** int(b.value)
        yield "fold", _num(v)
        return
    if op is Op.SUB and a == b:
        yield "self_subtract", Expr.number(0)
    if (op in SUMS and b.value == 0) or (op is Op.MUL and b.value == 1):
        yield "identity", a
    elif (op is Op.ADD and a.value == 0) or (op is Op.MUL and a.value == 1):
        yield "identity", b
    elif op is Op.MUL and (a.value == 0 or b.value == 0):
        yield "identity", Expr.number(0)
    if op is Op.POWER and b.value == 2 and a.op is not Op.VARIABLE:
        yield "square", Expr.combine(Op.MUL, a, a)
    if op is Op.MUL:
        if a.op in SUMS:
            yield (
                "distribute_left",
                Expr.combine(a.op, *(Expr.combine(Op.MUL, k, b) for k in a.children)),
            )
        if b.op in SUMS:
            yield (
                "distribute_right",
                Expr.combine(b.op, *(Expr.combine(Op.MUL, a, k) for k in b.children)),
            )


def moves(expr: Expr) -> tuple[Move, ...]:
    """Preorder. Exclude over-budget results before presenting actions to a policy."""
    actions = []

    def walk(node, address):
        try:
            for name, value in _local(node):
                try:
                    result = _change(expr, address, value)
                except Unsupported:
                    continue
                if len(result.render()) <= 256:
                    actions.append(Move(name, address, result))
        except Unsupported:
            pass  # A literal product or duplicated square may exceed the representation.
        for i, child in enumerate(node.children):
            walk(child, (*address, i))

    walk(expr, ())
    return tuple(actions)


def normal(expr: Expr) -> bool:
    """Expanded syntax. Terms may repeat. A blocked rule is never evidence of completion."""
    if not expr.children:
        return True
    left, right = expr.children
    if expr.op is Op.POWER:
        return left.op is Op.VARIABLE and right.value == 2
    if not left.variables and not right.variables:
        return False
    if expr.op is Op.MUL and (
        left.op in SUMS or right.op in SUMS or left.value in (0, 1) or right.value in (0, 1)
    ):
        return False
    if expr.op in SUMS and right.value == 0:
        return False
    if (expr.op is Op.ADD and left.value == 0) or (expr.op is Op.SUB and left == right):
        return False
    return normal(left) and normal(right)


def context(expr: Expr, assumption="real"):
    if len(expr.variables) != 1 or assumption not in ("real", "positive", "nonzero"):
        raise Unsupported("one dimensionless real symbol with a supported restriction required")
    (name,) = expr.variables

    def supported(node):
        if node.op is Op.POWER and node.children[1].value != 2:
            raise Unsupported("the rule library supports square powers only")
        for child in node.children:
            supported(child)

    supported(expr)
    if expr.size > 25 or expr.cost > 16 or len(expr.render()) > 192:
        raise Unsupported("source outside the search envelope")
    restrictions = {} if assumption == "real" else {assumption: (name,)}
    return Context(symbols={name: "1"}, **restrictions)


def check_move(expr: Expr, move: Move, domain: Context) -> Attempt:
    """Verify provenance and independent mathematical identity. Both gates must pass."""
    try:
        at(expr, move.address)
    except Invalid:
        legal = False
    else:
        legal = move in moves(expr)
    justification = f"axiom-poly-1 {move.rule} at {move.address}"
    step = Step(expr.render(), move.result.render(), "identity", justification)
    report = verify_step(step, domain)
    return Attempt(move.rule, move.address, step, legal, report)


def compact(move: Move):
    """Smallest resulting tree first. Prefer deeper local reductions on ties."""
    return move.result.size, -len(move.address)


Ranker = Callable[[Expr, tuple[Move, ...]], list[float]]


def _order(expr, actions, method, rank):
    if not actions or method == "outer":
        return actions
    if method == "inner":
        return sorted(actions, key=lambda a: -len(a.address))
    if method == "compact":
        return sorted(actions, key=compact)
    scores = rank(expr, actions)
    if len(scores) != len(actions) or not all(math.isfinite(x) for x in scores):
        raise ValueError("ranker must return one finite score per candidate")
    return [actions[j] for j in sorted(range(len(actions)), key=lambda i: -scores[i])]


def search(
    source: str,
    method="outer",
    limits=Limits(),
    *,
    assumption="real",
    rank: Ranker | None = None,
) -> Result:
    """Bounded depth-first backtracking. No target answer or reference is accepted."""
    if (
        not isinstance(limits, Limits)
        or method not in ("outer", "inner", "compact", "learned")
        or (rank is not None) != (method == "learned")
    ):
        raise ValueError("unknown search or ranker configuration")
    try:
        expression = parse(source)
        domain = context(expression, assumption)
    except (Invalid, Unsupported) as err:
        return Result(
            "MALFORMED" if isinstance(err, Invalid) else "UNSUPPORTED",
            str(err),
            source[:256] if type(source) is str else "",
            method,
            None,
            limits,
            0,
            (),
        )
    nodes = candidates = 0
    attempts = []
    seen = {expression}
    reason = "frontier exhausted within the finite rule language"

    def visit(state):
        nonlocal nodes, candidates, reason
        if normal(state.expression):
            return state
        if nodes == limits.nodes:
            reason = "node budget exhausted"
            return None
        nodes += 1
        actions = moves(state.expression)
        candidates += len(actions)
        for proposal in _order(state.expression, actions, method, rank):
            if proposal.result in seen:
                continue
            if len(attempts) == limits.calls:
                reason = "verification budget exhausted"
                break
            attempt = check_move(state.expression, proposal, domain)
            attempts.append(attempt)
            if not attempt.accepted:
                continue
            seen.add(proposal.result)
            result = visit(State(proposal.result, (*state.path, len(attempts) - 1)))
            if result is not None:
                return result
            if nodes == limits.nodes:
                reason = "node budget exhausted"
                break
        return None

    end = visit(State(expression, ()))
    if end is None:
        return Result(
            "INCONCLUSIVE",
            reason,
            expression.render(),
            method,
            domain,
            limits,
            nodes,
            tuple(attempts),
            candidates=candidates,
        )
    if not end.path:
        # A literal zero-step goal is not a newly verified derivation.
        return Result(
            "UNCHANGED",
            "already in the requested form",
            expression.render(),
            method,
            domain,
            limits,
            nodes,
            (),
            (),
            end.expression.render(),
            (),
            candidates,
        )
    return Result(
        "VERIFIED",
        "normal form reached by checked identities",
        expression.render(),
        method,
        domain,
        limits,
        nodes,
        tuple(attempts),
        end.path,
        end.expression.render(),
        (),
        candidates,
    )
