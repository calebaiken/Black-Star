"""Exact, bounded fixtures for restricted partitions and rational first integrals."""

from collections import Counter
from fractions import Fraction


def gap_counts(order, minimum=1, gap=2):
    """Coefficient counts with adjacent sizes separated by at least gap (gap >= 1)."""
    if not 0 <= order <= 64 or not 1 <= minimum <= 64 or not 1 <= gap <= 8:
        raise ValueError("partition fixture bounds")
    earlier = [[1] + [0] * order for _ in range(gap)]
    for p in range(minimum, order + 1):
        v = earlier[-1].copy()
        for n in range(p, order + 1):
            v[n] += earlier[0][n - p]
        earlier = earlier[1:] + [v]
    return tuple(earlier[-1])


def polynomial(terms, max_degree, max_bits, max_nodes):
    if not isinstance(terms, (list, tuple)) or len(terms) > max_nodes:
        raise ValueError("polynomial node limit")
    p = Counter()
    for i, j, a in terms:
        if (
            type(i) is not int
            or type(j) is not int
            or min(i, j) < 0
            or i + j > max_degree
            or not isinstance(a, (int, Fraction))
            or isinstance(a, bool)
        ):
            raise ValueError("invalid polynomial term")
        a = Fraction(a)
        if max(a.numerator.bit_length(), a.denominator.bit_length()) > max_bits:
            raise ValueError("coefficient bit limit")
        p[i, j] += a
    return {k: a for k, a in p.items() if a}


def rational_lie(numerator, denominator, field, *, max_degree=12, max_bits=32, max_nodes=64):
    """Return exact numerator of F.grad(N/D), restricted to D != 0."""
    n, d = (polynomial(t, max_degree, max_bits, max_nodes) for t in (numerator, denominator))
    if not d:
        raise ValueError("identically zero denominator")

    def derivative(a, b):
        grad = Counter()
        for (i, j), v in a.items():
            for (k, l), w in b.items():
                for axis, degree in enumerate((i, j)):
                    if degree:
                        grad[axis, i + k - (axis == 0), j + l - (axis == 1)] += v * w * degree
        return grad

    grad = derivative(n, d)
    grad.subtract(derivative(d, n))
    if not any(grad.values()):
        raise ValueError("constant quantities are inadmissible")
    result = Counter()
    for axis, component in enumerate((field.dx, field.dy)):
        f = polynomial(component, max_degree, max_bits, max_nodes)
        for (component_axis, i, j), a in grad.items():
            if component_axis == axis and a:
                for (k, l), b in f.items():
                    result[i + k, j + l] += a * b
    return tuple((i, j, a) for (i, j), a in sorted(result.items()) if a)
