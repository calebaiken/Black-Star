"""Bounds for the exact real function represented by a frozen Upward network.

No claim here concerns rounding in a matrix multiplication kernel. Endpoints
are integer multiples of 2**-40. A binary32 parameter has denominator dividing
2**149, making each affine endpoint an exact integer calculation before rounding.
"""

from decimal import Context, Decimal, localcontext
from functools import lru_cache
from itertools import combinations_with_replacement, pairwise

import torch
from torch import nn

from ..composition.expressions import Op
from .calculus import RULES, STOP
from .reach import Upward

ONE = 1 << 40
_DEN = 1 << 149
_ZERO = (0, 0)
_LEAVES = ((Op.NUMBER, False), (Op.VARIABLE, True))


def parameter(v):
    n, d = float(v).as_integer_ratio()
    if _DEN % d:
        raise ValueError("expected a dyadic binary32 value")
    return n * (_DEN // d)


def _divide(a, b):
    """Downward and upward bounds on a/b in integer units."""
    return a // b, -((-a) // b)


@lru_cache(maxsize=8192)
def sigmoid(x):
    """Outward bounds for logistic(x / ONE). Decimal.exp is correctly rounded."""
    if not isinstance(x, int):
        raise TypeError("expected integer fixed point")
    if x == 0:
        return ONE // 2, ONE // 2
    if x < 0:
        a, b = sigmoid(-x)
        return ONE - b, ONE - a
    if x >= 40 * ONE:
        # e**40 > 2**40, so the missing tail is below one integer unit.
        return ONE - 1, ONE
    with localcontext(Context(prec=80)):
        # For this range x / 2**40 has at most 42 significant decimal digits.
        e = (-Decimal(x) / ONE).exp()
        a, b = e.next_minus().as_integer_ratio()
        c, d = e.next_plus().as_integer_ratio()
    return _divide(ONE * d, c + d)[0], _divide(ONE * b, a + b)[1]


def tanh(lo, hi):
    return 2 * sigmoid(2 * lo)[0] - ONE, 2 * sigmoid(2 * hi)[1] - ONE


class Affine:
    def __init__(self, layer):
        if type(layer) is not nn.Linear or layer.bias is None:
            raise ValueError("expected an affine layer")
        values = (layer.weight, layer.bias)
        if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in values):
            raise ValueError("requires finite single-precision weights")
        self.rows = [
            (tuple(map(parameter, row)), parameter(intercept) * ONE)
            for row, intercept in zip(*(t.detach().tolist() for t in values), strict=True)
        ]

    def __call__(self, box):
        if not box or any(type(a) is not int or type(b) is not int or a > b for a, b in box):
            raise ValueError("invalid interval")
        result = []
        for row, intercept in self.rows:
            lo = hi = intercept
            for w, (a, b) in zip(row, box, strict=True):
                if w < 0:
                    a, b = b, a
                lo += w * a
                hi += w * b
            result.append((lo // _DEN, -((-hi) // _DEN)))
        return tuple(result)


class Network:
    """An interval extension of the specific smooth_mlp, with a scalar last input."""

    def __init__(self, net):
        if (
            type(net) is not nn.Sequential
            or len(net) != 5
            or any(type(net[i]) is not nn.Tanh for i in (1, 3))
        ):
            raise ValueError("expected the registered tanh network")
        self.layers = [Affine(net[i]) for i in (0, 2, 4)]
        self._cached = lru_cache(maxsize=4096)(self._box)

    def _box(self, counts, interval):
        x = tuple((n * ONE, n * ONE) for n in counts) + (interval,)
        first, second, last = self.layers
        for affine in (first, second):
            x = tuple(tanh(a, b) for a, b in affine(x))
        return last(x)

    def bound(self, counts, interval, splits=1):
        if type(splits) is not int or not 1 <= splits <= 16:
            raise ValueError("invalid subdivision count")
        if splits == 1:
            return self._cached(counts, interval)
        lo, hi = interval
        parts = [lo + (hi - lo) * j // splits for j in range(splits + 1)]
        boxes = [self._cached(counts, (a, b)) for a, b in pairwise(parts)]
        return tuple(hull(group) for group in zip(*boxes, strict=True))

    def clear(self):
        self._cached.cache_clear()


def hull(boxes):
    left, right = zip(*boxes, strict=True)
    return min(left), max(right)


def add(x, y):
    return x[0] + y[0], x[1] + y[1]


def kinds(*names):
    """Counts in the inherited embedding order, with initial padding index."""
    return (0,) + tuple(names.count(op) for op in Op)


def contexts(states, restricted):
    """The two inputs to the decision network are symmetric even at subtraction."""
    for a, b in combinations_with_replacement(states, 2):
        for op in (Op.ADD, Op.SUB, Op.MUL):
            yield op, a, b
    for a in states:
        if not restricted or a[1]:
            yield Op.POWER, a, _LEAVES[0]


def classify(op, left, right, box):
    """Lower bounds on signed expansion margin and allowed-versus-disallowed rule gaps."""
    a, b = left[1], right[1]
    active = a or b
    expand = (a and b) or (op == Op.POWER and a and left[0] not in (Op.NUMBER, Op.VARIABLE))
    target = RULES[op] if active else STOP
    bit, *logits = box

    def separation(allowed):
        return max(logits[i][0] for i in allowed) - max(
            hi for j, (_, hi) in enumerate(logits) if j not in allowed
        )

    return {
        "expand": bit[0] if expand else -bit[1],
        "rule": separation({target}),
        "typed": separation({target, RULES[op]}),
    }


def _message(dependency, op, interval):
    # The argument is a single sum of at most two sigmoids.
    span = interval[1] - interval[0]
    splits = min(8, 1 + span // (ONE // 512))
    ((lo, hi),) = dependency.bound(kinds(op), interval, splits)
    return sigmoid(lo)[0], sigmoid(hi)[1]


def propagate(net, rounds, restricted):
    """All heights up to j, then all child pairs, with a monotone interval hull."""
    history = [{key: _message(net, key[0], _ZERO) for key in _LEAVES}]
    for _ in range(rounds):
        previous = history[-1]
        inputs = {}
        for op, a, b in contexts(previous, restricted):
            key = op, int(a[1]) + int(b[1])
            inputs.setdefault(key, []).append(add(previous[a], previous[b]))
        # Preserve earlier enclosures to allow safe reuse across smaller depths.
        update = {key: [interval] for key, interval in previous.items()}
        for (op, count), values in inputs.items():
            update.setdefault((op, bool(count)), []).append(_message(net, op, hull(values)))
        history.append({key: hull(values) for key, values in update.items()})
    return history


def _decide(network, key, interval):
    op, left, right = key
    fixed = kinds(op) + kinds(left[0], right[0])
    for splits in (1, 4, 16):
        box = network.bound(fixed, interval, splits)
        margins = classify(*key, box)
        # The same endpoint formulas with lower and upper swapped bound each gap
        # above. If the entire box is strictly on one side of every threshold,
        # subdivision cannot help. A negative gap alone is still no witness.
        ceiling = classify(*key, [(b, a) for a, b in box])
        resolved = all(margins[k] > 0 or ceiling[k] < 0 for k in margins)
        if resolved or interval[1] - interval[0] < ONE // 4096:
            break
    return margins, resolved


def _record(key):
    op, a, b = key
    return [op.value, a[0].value, int(a[1]), b[0].value, int(b[1])]


def _inspect(network, dep, restricted, rounds):
    history = propagate(dep, rounds, restricted)
    cache = {}
    summaries = []
    unresolved = []
    for h in range(rounds, 0, -1):
        states = history[h - 1]
        gap = min(
            lo - ONE // 2 if active else ONE // 2 - hi
            for (_, active), (lo, hi) in states.items()
        )
        margins = []
        for key in contexts(states, restricted):
            _, left, right = key
            span = add(states[left], states[right])
            if key in cache:
                outer, m = cache[key]
                if not (outer[0] <= span[0] <= span[1] <= outer[1]):
                    raise ArithmeticError("lost enclosure inclusion")
            else:
                m, resolved = _decide(network, key, span)
                if resolved:
                    cache[key] = span, m
            margins.append(m)
            if min(m.values()) <= 0:
                unresolved.append([h, _record(key), list(span), m])
        summaries.append(
            {
                "height": h,
                "contexts": len(margins),
                "flag": gap,
                **{k: min(m[k] for m in margins) for k in ("rule", "expand", "typed")},
                "messages": [
                    [op.value, int(active), lo, hi] for (op, active), (lo, hi) in states.items()
                ],
            }
        )
    summaries.reverse()

    def prefix(*checks):
        for item in summaries:
            if min(item[k] for k in checks) <= 0:
                return item["height"] - 1
        return rounds

    return {
        "rounds": rounds,
        "bindings": prefix("flag"),
        "expansion": prefix("expand"),
        "canonical": prefix("flag", "expand", "rule"),
        "typed_execution": prefix("flag", "expand", "typed"),
        "bounds": summaries,
        "unresolved": unresolved,
    }


def certify(model):
    """Sufficient real-arithmetic conditions only. Failure to prove is inconclusive."""
    if type(model) is not Upward or not 1 <= model.rounds <= 14:
        raise ValueError("expected the bounded upward architecture")
    dep, net = Network(model.dependency), Network(model.decisions)
    try:
        return {
            "fixed_denominator": ONE,
            "dependent_bases": _inspect(net, dep, True, model.rounds),
            "all_bases": _inspect(net, dep, False, model.rounds),
        }
    finally:
        dep.clear()
        net.clear()


def concrete(model, expr):
    """Try to determine every exact-real decision for a single in-radius witness."""
    if type(model) is not Upward or expr.depth - 1 > model.rounds:
        raise ValueError("the occurrence tree must be inside the message radius")
    dep, net = Network(model.dependency), Network(model.decisions)

    def bit(x, bound=0):
        return 1 if x[0] > bound else 0 if x[1] < bound else None

    def visit(node):
        k = node.op
        if not node.children:
            return _message(dep, k, _ZERO), []
        (x, p), (y, q) = map(visit, node.children)
        total = add(x, y)
        a, *rules = net.bound(kinds(k) + kinds(*(child.op for child in node.children)), total)
        winner = next(
            (
                i
                for i, (lo, _) in enumerate(rules)
                if all(hi < lo for j, (_, hi) in enumerate(rules) if j != i)
            ),
            None,
        )
        step = [bit(a), winner, bit(x, ONE // 2), bit(y, ONE // 2)]
        return _message(dep, k, total), [step, *p, *q]

    try:
        _, program = visit(expr)
        return program if all(None not in row for row in program) else None
    finally:
        dep.clear()
        net.clear()
