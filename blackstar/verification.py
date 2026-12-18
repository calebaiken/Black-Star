"""SENTINEL structured reports. Numeric checks apply only to supplied samples."""

import ast
import math
from dataclasses import dataclass
from fractions import Fraction

import sympy as sp
import torch

from .sentinel import ENERGY, LENGTH, MASS, ONE, TIME, VELOCITY, DimensionError, Quantity, parse

UNITS = {
    "1": Quantity(1, ONE),
    "kg": Quantity(1, MASS),
    "g": Quantity(Fraction(1, 1000), MASS),
    "m": Quantity(1, LENGTH),
    "cm": Quantity(Fraction(1, 100), LENGTH),
    "km": Quantity(1000, LENGTH),
    "s": Quantity(1, TIME),
    "h": Quantity(3600, TIME),
    "m/s": Quantity(1, VELOCITY),
    "km/h": Quantity(Fraction(5, 18), VELOCITY),
    "J": Quantity(1, ENERGY),
    "N": Quantity(1, ENERGY / LENGTH),
}


def convert(value, source, target):
    ratio = UNITS[source] / UNITS[target]
    if ratio.dimension != ONE:
        raise DimensionError("incompatible conversion")
    return Fraction(value) * ratio.value


def natural_power(dimension):
    """Mass dimension with hbar=c=1. No implicit numerical unit conversion."""
    m, l, t, *other = dimension.powers
    if any(other):
        raise DimensionError("only mechanical dimensions supported")
    return m - l - t


@dataclass(frozen=True)
class Report:
    outcome: str
    check: str
    detail: str
    assumptions: tuple[str, ...] = ()
    error: float | None = None
    version: str = "sentinel-2"


def parts(text, symbols):
    """Allow a single outer division by a declared variable, retaining its domain."""
    if not 0 < len(text) <= 256 or "#" in text or "\\" in text:
        raise ValueError("invalid input")
    expr = ast.parse(text.strip(), mode="eval").body
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        if isinstance(expr.right, ast.Name) and expr.right.id in symbols:
            arg = parse(ast.get_source_segment(text.strip(), expr.left), symbols)
            den = parse(expr.right.id, symbols)
            return arg.value, den.value, arg.dimension / den.dimension, {expr.right.id}
        if parse(ast.get_source_segment(text.strip(), expr.right), symbols).value == 0:
            raise ZeroDivisionError
    arg = parse(text, symbols)
    return arg.value, sp.Integer(1), arg.dimension, set()


def verify(candidate, reference, symbols, nonzero=(), operation="identity", variable="x"):
    """Polynomial identities on real variables, with optional nonzero assumptions."""
    conditions = tuple(sorted(f"{v}!=0" for v in nonzero))
    if set(nonzero) - symbols.keys():
        return Report("UNSUPPORTED", operation, "undeclared assumption")
    try:
        a, b, d, domain = parts(candidate, symbols)
        p, q, e, expected = parts(reference, symbols)
        if operation in ("derivative", "primitive"):
            if variable not in symbols or domain or expected:
                raise ValueError("require polynomial and declared differentiation variable")
            if operation == "derivative":
                p = sp.diff(p, sp.Symbol(variable))
                e = e / symbols[variable]
            else:
                a = sp.diff(a, sp.Symbol(variable))
                d = d / symbols[variable]
        elif operation != "identity":
            raise ValueError("unknown operation")
        if d != e:
            raise DimensionError("incompatible dimensions")
        if sp.expand(a * q - p * b) != 0:
            return Report(
                "CONTRADICTED", operation, "nonzero polynomial difference", conditions
            )
        missing = (domain | expected) - set(nonzero)
        if missing:
            return Report(
                "ASSUMPTION_DEPENDENT",
                operation,
                "requires nonzero " + ",".join(sorted(missing)),
                conditions,
            )
        return Report("VERIFIED", operation, "exact identity on declared domain", conditions)
    except DimensionError as exc:
        return Report("DIMENSIONALLY_INCONSISTENT", operation, str(exc), conditions)
    except ZeroDivisionError:
        return Report("CONTRADICTED", operation, "undefined divisor", conditions)
    except (SyntaxError, ValueError, RecursionError):
        return Report("UNSUPPORTED", operation, "outside bounded grammar", conditions)


def residual(values, check="equation", tolerance=1e-6, scale=1.0):
    if not math.isfinite(scale) or scale <= 0 or tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("invalid scale or tolerance")
    if values.numel() == 0:
        return Report("INCONCLUSIVE", check, "empty sample")
    if not (values.is_floating_point() or values.is_complex()):
        raise TypeError("expected floating point or complex residuals")
    error = values.abs().max().item() / scale
    eps = torch.finfo(values.dtype).eps
    if not math.isfinite(error) or tolerance < eps:
        return Report(
            "NUMERICALLY_UNRESOLVED",
            check,
            f"nonfinite result or tolerance below epsilon {eps}",
        )
    return Report(
        "VERIFIED" if error <= tolerance else "CONTRADICTED",
        check,
        f"sampled max/scale, tolerance {tolerance}, epsilon {eps}",
        error=error,
    )


def differential(equation, initial, boundary, **kwargs):
    """Inputs are precomputed residuals, never model text."""
    return [
        residual(v, k, **kwargs)
        for v, k in [(equation, "equation"), (initial, "initial"), (boundary, "boundary")]
    ]


def balance(values, work, **kwargs):
    """Last axis is time. Supply integrated work over each interval."""
    if values.diff().shape != work.shape:
        raise ValueError("one work increment per interval required")
    return residual(values.diff() - work, "balance", **kwargs)


def convergence(coarse, medium, fine, min_order=1.0):
    """Inputs co-located on the same grid, successive step halvings."""
    if coarse.shape != medium.shape or coarse.shape != fine.shape:
        raise ValueError("align samples first")
    a, b = (coarse - medium).norm().item(), (medium - fine).norm().item()
    if min(a, b) <= 0 or not math.isfinite(a + b):
        return Report("NUMERICALLY_UNRESOLVED", "convergence", "no resolvable error ratio")
    order = math.log2(a / b)
    return Report(
        "VERIFIED" if order >= min_order else "CONTRADICTED",
        "convergence",
        f"observed order {order:g}",
    )
