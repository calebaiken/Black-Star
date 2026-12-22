"""Recount X without models or symbolic packages. Forward duals check the supplied calculus."""

from functools import lru_cache

import numpy as np

from .composition_checks import identical
from .regrade_algebra import _dual, _parse, _value, correct
from .repeat_composition import require


@lru_cache(maxsize=8192)
def check_label(prompt, v, derivative, d, m):
    src, prime, times = [_parse(p[5:]) for p in (prompt, d, m)]
    # D+1 points prove equality for polynomials of degree at most D.
    degree = max(
        _dual(src, v, 0)[2] + 1, _dual(prime, v, 0)[2], _dual(times, v, 0)[2], derivative[0][0]
    )
    require(degree <= 64, "degree bound")
    for x in range(degree + 1):
        f, y, _ = _dual(src, v, x)
        identical(_value(derivative, x), y, "differentiated input")
        identical(_dual(prime, v, x)[0], y, "first target")
        identical(_dual(times, v, x)[0], x * f, "second target")


def check(answers, rows, refs, observed):
    counts = []
    for i, (r, row, ref) in enumerate(zip(answers, rows, refs, strict=True)):
        v = ref["fields"]["variable"]
        d = tuple(map(tuple, ref["derivative"]))
        check_label(row["prompt"], v, d, *ref["future"])
        value = r["text"]
        valid = bool(value) and correct(value, v, d)
        fields = r["fields"] == ref["fields"]
        shift = r["shift"] == ref["shift"]
        product = r["product"] == ref["product"]
        counts.append(
            {
                "operands": fields,
                "product": product,
                "shift": shift,
                "route": shift and product,
                "joint": fields and shift and product,
                "equivalent": valid,
                "verified": valid and bool(observed["sentinel_verified"][i]),
                "no_output": value is None,
            }
        )
    return {key: np.array([r[key] for r in counts], float) for key in counts[0]}
