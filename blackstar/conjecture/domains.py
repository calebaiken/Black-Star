"""Finite partition languages and dimensionless continuous planar dynamics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import isfinite
from random import Random

from .ir import BASIS, LIMIT, Candidate, Parts, Sequence, identifier


def grammar(domain):
    for size in (1, 2, 3):
        for indices in combinations(range(1, LIMIT[domain] + 1), size):
            for signs in product((1, -1), repeat=size - 1):
                yield Candidate(
                    domain, (indices[0], *(s * i for s, i in zip(signs, indices[1:])))
                )


def coefficients(parts, order):
    """Exact counting DP. Each color is an independent multiset."""
    if not 0 <= order <= 128 or not 1 <= len(parts) <= 4:
        raise ValueError("partition coefficient budget")
    values = [1] + [0] * order
    for restriction in parts:
        for size in restriction.sizes():
            prev = values.copy()
            for n in range(size, order + 1):
                values[n] += values[n - size]
                if restriction.cap is not None:
                    cut = n - (restriction.cap + 1) * size
                    if cut >= 0:
                        values[n] -= prev[cut]
    return Sequence(tuple(values))


@dataclass(frozen=True)
class Field:
    # Sparse (x exponent, y exponent, exact integer coefficient) triples per component.
    dx: tuple
    dy: tuple

    def __post_init__(self):
        for component in (self.dx, self.dy):
            if len(component) > 64 or any(
                type(i) is not int
                or type(j) is not int
                or type(a) is not int
                or min(i, j) < 0
                or i + j > 12
                or abs(a) > 10**6
                for i, j, a in component
            ):
                raise ValueError("field outside polynomial budget")
            if len({(i, j) for i, j, _ in component}) != len(component):
                raise ValueError("duplicate monomial")

    def at(self, x, y):
        return tuple(sum(a * x**i * y**j for i, j, a in p) for p in (self.dx, self.dy))


def field_for(target):
    """Plant H using F=(1+x²+y²)(H_y,-H_x) and collect coefficients."""
    dx, dy = {}, {}
    for t in target.terms:
        i, j = BASIS[abs(t) - 1]
        sign = 1 if t > 0 else -1
        for a, b in ((0, 0), (2, 0), (0, 2)):
            if j:
                p = (i + a, j - 1 + b)
                dx[p] = dx.get(p, 0) + j * sign
            if i:
                p = (i - 1 + a, j + b)
                dy[p] = dy.get(p, 0) - i * sign

    def pack(p):
        return tuple((i, j, c) for (i, j), c in sorted(p.items()) if c)

    return Field(pack(dx), pack(dy))


GRID = tuple(product((-2, -1, 1, 2), (-2, -1, 1, 2)))


@dataclass(frozen=True)
class Observation:
    domain: str
    rows: tuple[tuple[int | float, ...], ...]

    def __post_init__(self):
        width = {"A": 1, "B": 4}.get(self.domain)

        def valid(value):
            return type(value) is int or (
                self.domain == "B" and type(value) is float and isfinite(value)
            )

        if (
            width is None
            or not isinstance(self.rows, tuple)
            or not 1 <= len(self.rows) <= 128
            or any(
                not isinstance(row, tuple) or len(row) != width or not all(map(valid, row))
                for row in self.rows
            )
        ):
            raise ValueError("invalid observation table")


@dataclass(frozen=True)
class Case:
    family: str
    observation: Observation
    truth: Candidate
    system: tuple[Parts, ...] | Field

    @property
    def key(self):
        return self.truth.structure_id

    def record(self):
        return asdict(self)


def partition_cases():
    def case(family, terms, parts):
        c = Candidate("A", tuple(sorted(terms, key=abs)))
        obs = Observation("A", tuple((v,) for v in coefficients(parts, 12).values))
        return Case(family, obs, c, parts)

    for a, b in combinations(range(1, 13), 2):
        # The modular restriction selects the two endpoints of this interval.
        yield case("two_free", (a, b), (Parts(a, b, b - a, (a % (b - a),)),))
    for a in range(1, 7):
        for b in range(2 * a, 13, a):
            cap = Parts(a, a, cap=b // a - 1)
            yield case("capped", (a, -b), (cap,))
            for c in range(1, 13):
                if c not in (a, b):
                    yield case("capped_plus_free", (a, -b, c), (cap, Parts(c, c)))


def dynamics_cases():
    for c in grammar("B"):
        powers = [BASIS[abs(t) - 1] for t in c.terms]
        axes = {0 if j == 0 else 1 if i == 0 else 2 for i, j in powers}
        if len(c.terms) == 2 and axes == {0, 1}:
            family = "separable"
        elif len(c.terms) == 2 and len(axes) == 2 and 2 in axes:
            family = "pure_mixed"
        elif len(c.terms) == 3 and axes == {0, 1, 2}:
            family = "coupled"
        else:
            continue
        field = field_for(c)
        obs = Observation("B", tuple((x, y, *field.at(x, y)) for x, y in GRID))
        yield Case(family, obs, c, field)


def partitions(domain):
    """Commit once by public structure, independent of model seed or outcomes."""
    if domain not in LIMIT:
        raise ValueError("unknown domain")
    groups = {}
    seen = set()
    observations = set()
    for case in partition_cases() if domain == "A" else dynamics_cases():
        obs = identifier(case.observation.rows)
        if case.key in seen:
            continue
        if obs in observations:
            raise ValueError("ambiguous observations across constructions")
        seen.add(case.key)
        observations.add(obs)
        groups.setdefault(case.family, []).append(case)
    splits = {s: [] for s in ("train", "development", "smoke", "final")}
    for name, rows in sorted(groups.items()):
        Random("conjecture-lab-v1:" + name).shuffle(rows)
        held = name in ("capped_plus_free", "coupled")
        splits["smoke"].extend(rows[:2])
        splits["development"].extend(rows[2:4])
        end = 12 if held else 8
        splits["final"].extend(rows[4:end])
        if not held:
            splits["train"].extend(rows[end:])
    return splits
