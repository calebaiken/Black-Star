"""Independent invariant regions for the archived scalar readers.

Only the checkpoint loader and JSON reader are shared with the interval audit.
The arithmetic here uses directed decimal rounding. The nonlinear enclosures
do not call exp, tanh or sigmoid from a numerical library.
"""

import argparse
from decimal import ROUND_CEILING, ROUND_FLOOR, Context, Decimal
from functools import lru_cache
from itertools import product
from pathlib import Path

D = Decimal
DOWN = Context(prec=72, rounding=ROUND_FLOOR)
UP = Context(prec=72, rounding=ROUND_CEILING)
ZERO, ONE, TWO = D(0), D(1), D(2)
N = D(1 << 42)
TINY = D("0.0000152587890625")  # 2**-16, independent of ambient context
TAIL = UP.multiply(UP.multiply(TINY, TINY), UP.multiply(TINY, TINY))
KINDS = ("padding", "num", "var", "+", "-", "*", "**")
LEAVES = (("num", 0), ("var", 1))
TYPES = (*LEAVES, *product(KINDS[3:], (0, 1)))


@lru_cache(maxsize=16384)
def logistic(t):
    if t.is_signed() and t:
        lower, upper = logistic(t.copy_abs())
        return DOWN.subtract(ONE, upper), UP.subtract(ONE, lower)
    if t >= 64:
        return DOWN.subtract(ONE, TAIL), ONE
    # (1-t/N)^N <= exp(-t) <= (1+t/N)^(-N).
    low = DOWN.subtract(ONE, UP.divide(t, N))
    high = UP.divide(ONE, DOWN.add(ONE, DOWN.divide(t, N)))
    for _ in range(42):
        low = DOWN.multiply(low, low)
        high = UP.multiply(high, high)
    return DOWN.divide(ONE, UP.add(ONE, high)), UP.divide(ONE, DOWN.add(ONE, low))


def activation(bounds, error, final=False):
    a, b = bounds
    if final:
        low, high = logistic(a)[0], logistic(b)[1]
    else:
        left = logistic(DOWN.multiply(TWO, a))[0]
        right = logistic(UP.multiply(TWO, b))[1]
        low = DOWN.subtract(DOWN.multiply(TWO, left), ONE)
        high = UP.subtract(UP.multiply(TWO, right), ONE)
    return DOWN.subtract(low, error), UP.add(high, error)


def partition(pair):
    a, b = pair
    for i in range(16):

        def coordinate(context, k):
            return context.divide(
                context.add(context.multiply(D(16 - k), a), context.multiply(D(k), b)), D(16)
            )

        yield coordinate(DOWN, i), coordinate(UP, i + 1)


def weights(model, name):
    import torch

    seq = getattr(model, name)
    if len(seq) != 5 or type(seq[1]) is not torch.nn.Tanh or type(seq[3]) is not torch.nn.Tanh:
        raise ValueError("unexpected activation")
    result = []
    for layer in seq[::2]:
        if type(layer) is not torch.nn.Linear or layer.weight.dtype != torch.float32:
            raise ValueError("unexpected affine layer")
        rows = []
        for w, b in zip(
            layer.weight.detach().tolist(), layer.bias.detach().tolist(), strict=True
        ):
            rows.append((D.from_float(b), tuple(map(D.from_float, w))))
        result.append(rows)
    return result


def forward(params, counts, span, error):
    box = tuple((D(i), D(i)) for i in counts) + (span,)
    for i, layer in enumerate(params):
        nxt = []
        for bias, row in layer:
            low = high = bias
            for w, (a, b) in zip(row, box, strict=True):
                if w < 0:
                    a, b = b, a
                low = DOWN.fma(w, a, low)
                high = UP.fma(w, b, high)
            bounds = (DOWN.subtract(low, error), UP.add(high, error))
            nxt.append(activation(bounds, error) if i < 2 else bounds)
        box = nxt
    return tuple(box)


def input_counts(*kinds):
    return tuple(kinds.count(name) for name in KINDS)


def states(record):
    msg = record["all_bases"]["bounds"][-1]["messages"]
    den = D(record["fixed_denominator"])
    delta = D("0.00005")
    regions = {
        (kind, active): (
            DOWN.subtract(DOWN.divide(D(lo), den), delta),
            UP.add(UP.divide(D(hi), den), delta),
        )
        for kind, active, lo, hi in msg
    }
    if (
        len(msg) != len(TYPES)
        or set(regions) != set(TYPES)
        or any(a > b or a < -1 or b > 2 for a, b in regions.values())
    ):
        raise ValueError("incomplete candidate regions")
    return regions


def margin(parts):
    return tuple(map(min, zip(*parts, strict=True)))


def check(model, record, error):
    if not error.is_finite() or error < 0:
        raise ValueError("invalid perturbation")
    dep, decision = weights(model, "dependency"), weights(model, "decisions")
    regions = states(record)

    @lru_cache(maxsize=4096)
    def visit(op, left, right, span):
        element = input_counts(op)
        internal = left is not None
        active = (left[1] or right[1]) if internal else int(op == "var")
        (logit,) = forward(dep, element, span, error)
        h = activation(logit, error, final=True)
        low, high = regions[op, active]
        slack = min(DOWN.subtract(h[0], low), DOWN.subtract(high, h[1]))
        binding = logit[0] if active else logit[1].copy_negate()
        if not internal:
            return slack, binding, D(100), D(100)
        features = element + input_counts(left[0], right[0])
        bit, *rules = forward(decision, features, span, error)
        selected = bool(left[1] and right[1]) if op != "**" else left[1] and left[0] != "var"
        expansion = bit[0] if selected else bit[1].copy_negate()
        opcode = KINDS.index(op) - 2
        valid = [opcode] if active else [0, opcode]
        gap = DOWN.subtract(
            max(rules[i][0] for i in valid),
            max(r[1] for i, r in enumerate(rules) if i not in valid),
        )
        return slack, binding, expansion, gap

    errors = []
    n = 0
    minima = [D(100)] * 4

    def evaluate(op, left=None, right=None):
        nonlocal n, minima
        n += 1
        if left is None:
            total = (error.copy_negate(), error)
        else:
            a, b = regions[left], regions[right]
            total = (
                DOWN.subtract(DOWN.add(a[0], b[0]), error),
                UP.add(UP.add(a[1], b[1]), error),
            )

        def bounds(span):
            return visit(op, left, right, span)

        result = bounds(total)
        # Inclusion: a proof over the full sum interval covers all 16 subintervals.
        if min(result) <= 0:
            result = margin(bounds(part) for part in partition(total))
        minima = margin([minima, result])
        if min(result) <= 0:
            errors.append([op, left, right, [str(x) for x in result]])

    for leaf, _ in LEAVES:
        evaluate(leaf)
    for op, left, right in product(KINDS[3:], TYPES, TYPES):
        if op != "**" or right == LEAVES[0]:
            evaluate(op, left, right)
    visit.cache_clear()
    if n != 312:
        raise ValueError("incomplete context enumeration")
    return {
        "error": str(error),
        "closed_and_typed": not errors,
        "contexts": n,
        "nonpositive": errors,
        "margins": dict(
            zip(("closure", "binding", "expansion", "typed"), map(str, minima), strict=True)
        ),
    }


def audit(work):
    from blackstar.autonomy.frozen import restored
    from blackstar.geometry.records import read

    records = read(Path("results/autonomy/reach/enclosures.json.gz"))
    result = []
    for stage in ("pilot", "confirm"):
        archive = restored(work, "reach", stage)
        for record in records:
            if record["stage"] != stage:
                continue
            key = record["name"], record["seed"]
            expected = archive.fits[key]["checkpoints"]["last"]["weights_sha256"]
            if expected != record["weights_sha256"]:
                raise ValueError("unmatched model")
            model = archive.model(*key)
            pair = [check(model, record["bounds"], e) for e in (ZERO, D("0.000001"))]
            result.append(
                {"name": key[0], "seed": key[1], "weights_sha256": expected, "checks": pair}
            )
            print(*key, [len(entry["nonpositive"]) for entry in pair], flush=True)
    if len(result) != 16 or len({(r["name"], r["seed"]) for r in result}) != 16:
        raise ValueError("missing reader")
    return result


if __name__ == "__main__":
    from blackstar.geometry.records import publish

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.output, audit(args.root))
