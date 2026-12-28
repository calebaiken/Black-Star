"""Independent bounded graders. Only the post-grading metrics consult a planted target."""

from collections import Counter
from fractions import Fraction
from types import SimpleNamespace

import sympy as sp

from .domains import coefficients
from .panels import ATOMS, program_terms, reachable
from .verify import _multiply, series


def gradient(terms, x, y):
    return (
        sum(a * i * x ** (i - 1) * y**j for i, j, a in terms if i),
        sum(a * j * x**i * y ** (j - 1) for i, j, a in terms if j),
    )


def wedge(left, right):
    """Nonzero Jacobian determinant certifies generic functional independence in the plane."""
    result = Counter()
    for i, j, a in left:
        for k, l, b in right:
            if i * l - j * k:
                result[i + k - 1, j + l - 1] += a * b * (i * l - j * k)
    return any(result.values())


def cross_product(parts, terms):
    # Literal finite sums for capped factors; unit denominators can be cleared in Z[[q]].
    left = right = [1]

    def binomial(n):
        return [1] + [0] * (n - 1) + [-1]

    for p in parts:
        for s in p.sizes():
            if p.cap is None:
                right = _multiply(right, binomial(s))
            else:
                left = _multiply(left, [int(i % s == 0) for i in range(s * p.cap + 1)])
    for t in terms:
        if t > 0:
            left = _multiply(left, binomial(t))
        else:
            right = _multiply(right, binomial(-t))
    return left == right


def grade(system, obs, c):
    if c.domain == "A":
        terms = tuple(2 * t for t in c.terms)
        gf = SimpleNamespace(domain="A", terms=terms)
        prefix = series(gf, len(obs.rows) - 1) == tuple(r[0] for r in obs.rows)
        stress = prefix and series(gf, 64) == coefficients(system, 64).values
        return prefix, stress, stress and cross_product(system, terms)
    terms = program_terms(c)

    def residual(x, y, u, v):
        hx, hy = gradient(terms, x, y)
        return hx * u + hy * v

    screened = all(residual(*r) == 0 for r in obs.rows)
    stress = screened and all(
        residual(x, y, *system.at(x, y)) == 0 for x, y in ((3, 2), (0, -3), (Fraction(1, 2), 1))
    )
    if not stress:
        return screened, False, False
    result = Counter()
    for i, j, a in terms:
        if i:
            for k, l, b in system.dx:
                result[i - 1 + k, j + l] += i * a * b
        if j:
            for k, l, b in system.dy:
                result[i + k, j - 1 + l] += j * a * b
    return True, True, not any(result.values())


def reconstruct(obs, support=None):
    """Observation-only Euler inversion or exact homogeneous Lie-matrix elimination."""
    atoms = ATOMS[obs.domain]
    if obs.domain == "A":
        v = [r[0] for r in obs.rows]
        out = []
        for k in range(1, len(v)):
            a = v[k]
            if not a:
                continue
            if abs(a) > 4:
                return []
            out.append((k, 0, a))
            for _ in range(abs(a)):
                if a > 0:
                    for n in range(len(v) - 1, k - 1, -1):
                        v[n] -= v[n - k]
                else:
                    for n in range(k, len(v)):
                        v[n] += v[n - k]
        if support is not None and {(i, j) for i, j, _ in out} != {
            atoms[k - 1] for k in support
        }:
            return []
        return [tuple(out)] if out else []
    basis = atoms if support is None else [atoms[k - 1] for k in support]
    rows = []
    for x, y, u, v in obs.rows:
        rows.append(
            [
                (i * x ** (i - 1) * y**j * u if i else 0)
                + (j * x**i * y ** (j - 1) * v if j else 0)
                for i, j in basis
            ]
        )
    return [
        tuple((i, j, Fraction(a)) for (i, j), a in zip(basis, vec) if a)
        for vec in sp.Matrix(rows).nullspace()
    ]


def reconstructed_actions(obs, support=None, limit=3):
    for poly in reconstruct(obs, support):
        _, candidate = reachable(obs.domain, poly, limit)
        # Failed reconstruction is an attempted raw output, with no replacement for free.
        yield candidate.terms if candidate else None
