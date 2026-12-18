"""Exact, multiplicative SI scales plus explicit absolute temperature conversions."""

import re
from fractions import Fraction
from typing import NamedTuple

from ..sentinel import ENERGY, LENGTH, ONE, TIME, Dimension, DimensionError
from ..verification import UNITS
from .types import Evidence, Outcome, Refusal, Report, require


class Unit(NamedTuple):
    scale: Fraction
    dimension: Dimension
    offset: Fraction = Fraction(0)


TABLE = {name: Unit(q.value, q.dimension) for name, q in UNITS.items()}
for i, name in enumerate(("kg", "m", "s", "A", "K", "mol", "cd")):
    TABLE[name] = Unit(Fraction(1), Dimension(tuple(int(i == j) for j in range(7))))
TABLE.update(
    {
        "mm": Unit(Fraction(1, 1000), LENGTH),
        "ms": Unit(Fraction(1, 1000), TIME),
        "min": Unit(Fraction(60), TIME),
        "Hz": Unit(Fraction(1), ONE / TIME),
        "W": Unit(Fraction(1), ENERGY / TIME),
        "Pa": Unit(Fraction(1), ENERGY / LENGTH**3),
        "kWh": Unit(Fraction(3600000), ENERGY),
        "eV": Unit(Fraction(1602176634, 10**28), ENERGY),
        "degC": Unit(Fraction(1), TABLE["K"].dimension, Fraction(27315, 100)),
        "degF": Unit(Fraction(5, 9), TABLE["K"].dimension, Fraction(45967, 180)),
    }
)


def exact(s):
    if type(s) is int:
        require(abs(s) <= 10**24, "number is too large")
        return Fraction(s)
    require(
        isinstance(s, str)
        and len(s) <= 64
        and re.fullmatch(r"[+-]?[0-9]{1,24}(?:/[0-9]{1,24}|\.[0-9]{1,24})?", s),
        "use a bounded decimal or fraction string",
    )
    try:
        return Fraction(s)
    except ZeroDivisionError as exc:
        raise Refusal("undefined denominator", Outcome.DOMAIN_VIOLATION) from exc


def unit(text):
    require(isinstance(text, str) and 0 < len(text) <= 64, "invalid unit")
    if text in TABLE:
        return TABLE[text]
    parts = re.split(r"([*/])", text)
    require(len(parts) <= 15, "compound unit too long")
    scale, dim = Fraction(1), ONE
    for i in range(0, len(parts), 2):
        match = re.fullmatch(r"([a-zA-Z]+|1)(?:\^(-?[1-9]))?", parts[i])
        require(match and match[1] in TABLE, "unrecognized unit or exponent")
        factor = TABLE[match[1]]
        require(not factor.offset, "offset units cannot be composed")
        power = int(match[2] or 1) * (-1 if i and parts[i - 1] == "/" else 1)
        scale *= factor.scale**power
        dim = dim * factor.dimension**power
    return Unit(scale, dim)


def dimension(value):
    if isinstance(value, str):
        u = unit(value)
        require(not u.offset, "use coherent SI variables for expressions")
        return u.dimension
    require(
        isinstance(value, (tuple, list))
        and len(value) == 7
        and all(type(i) is int and abs(i) <= 32 for i in value),
        "expected seven bounded integer SI powers",
    )
    return Dimension(tuple(value))


def convert(value, source, target):
    a, b = unit(source), unit(target)
    if a.dimension != b.dimension:
        raise DimensionError("incompatible conversion")
    si = exact(value) * a.scale + a.offset
    if a.dimension == TABLE["K"].dimension and si < 0:
        raise Refusal("absolute temperature below zero", Outcome.DOMAIN_VIOLATION)
    return (si - b.offset) / b.scale


def conversion(value, source, target, candidate):
    expected = convert(value, source, target)
    ok = expected == exact(candidate)
    return Report(
        Outcome.VERIFIED if ok else Outcome.CONTRADICTED,
        "conversion",
        "exact affine conversion through SI",
        evidence=(Evidence("rational", "expected " + str(expected) + " " + target),),
    )


def natural(source, candidate, convention):
    """Reduce M,L,T to energy powers only under both explicit conventions."""
    require(
        convention == "hbar=c=1" and type(candidate) is int,
        "explicit hbar=c=1 convention and integer power required",
    )
    m, l, t, *rest = dimension(source).powers
    require(not any(rest), "charge, temperature and amount need additional conventions")
    return Report(
        Outcome.VERIFIED if candidate == m - l - t else Outcome.DIMENSIONALLY_INCONSISTENT,
        "natural",
        "energy exponent only",
        relation="dimensions",
        evidence=(Evidence("mass dimension", str(m - l - t)),),
        assumptions=(convention,),
    )
