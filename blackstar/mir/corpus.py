"""Frozen domain-sensitive equivalence corpus for MIR evaluation.

Labels follow total-on-domain semantics:
- valid: both sides defined everywhere on the assumed domain and equal;
- conditional: equal wherever both sides are defined, but not total;
- refuted: at least one point on the assumed domain where both sides are
  defined and differ.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .guards import Assumptions


@dataclass(frozen=True)
class EquivalenceCase:
    id: str
    category: str
    lhs: str
    rhs: str
    expected: str
    assumptions: Assumptions = field(default_factory=Assumptions)
    note: str = ""


def _a(pos=(), nonneg=(), nonzero=(), neg=(), excluded=()) -> Assumptions:
    return Assumptions(
        positive=frozenset(pos),
        nonnegative=frozenset(nonneg),
        nonzero=frozenset(nonzero),
        negative=frozenset(neg),
        excluded=frozenset(excluded),
    )


def _case(id, category, lhs, rhs, expected, assumptions=None, note="") -> EquivalenceCase:
    return EquivalenceCase(id, category, lhs, rhs, expected, assumptions or Assumptions(), note)


CASES: tuple[EquivalenceCase, ...] = (
    # polynomial identities (total on R)
    _case("P01", "polynomial", "(x+1)**2", "x**2+2*x+1", "valid"),
    _case("P02", "polynomial", "(x+y)*(x-y)", "x**2-y**2", "valid"),
    _case("P03", "polynomial", "x**3-1", "(x-1)*(x**2+x+1)", "valid"),
    _case("P04", "polynomial", "(a+b)**2-(a-b)**2", "4*a*b", "valid"),
    _case("P05", "polynomial", "x**4-y**4", "(x**2-y**2)*(x**2+y**2)", "valid"),
    _case("P06", "polynomial", "(x+2*y)**3", "x**3+6*x**2*y+12*x*y**2+8*y**3", "valid"),
    _case("P07", "polynomial", "(x+1)**2", "x**2+1", "refuted"),
    _case("P08", "polynomial", "(x+y)**2", "x**2+y**2", "refuted"),
    _case("P09", "polynomial", "x**3+1", "(x+1)**3", "refuted"),
    _case("P10", "polynomial", "(x-1)*(x+1)", "x**2+1", "refuted"),
    # rational identities: conditional on excluded points
    _case("R01", "rational", "(x**2-1)/(x-1)", "x+1", "conditional"),
    _case("R02", "rational", "x/x", "1", "conditional"),
    _case("R03", "rational", "x**2/x", "x", "conditional"),
    _case("R04", "rational", "1/(1/x)", "x", "conditional"),
    _case("R05", "rational", "(x*y)/(x*z)", "y/z", "conditional"),
    _case("R06", "rational", "1/(x-1)+1/(x+1)", "2*x/(x**2-1)", "conditional"),
    _case("R07", "rational", "(x**2-1)/(x-1)", "x+1", "valid", _a(excluded=("x-1",))),
    _case("R08", "rational", "x/x", "1", "valid", _a(excluded=("x",))),
    _case("R09", "rational", "x**2/x", "x", "valid", _a(excluded=("x",))),
    _case("R10", "rational", "(x*y)/(x*z)", "y/z", "valid", _a(excluded=("x", "z"))),
    _case("R11", "rational", "1/(x*y)", "1/x*1/y", "valid", _a(excluded=("x", "y"))),
    _case("R12", "rational", "(x+1)/x", "1", "refuted"),
    _case("R13", "rational", "(x**2+1)/(x**2+2)", "1", "refuted"),
    _case("R14", "rational", "1/(x-1)+1/(x+1)", "2*x/(x**2+1)", "refuted"),
    _case("R15", "rational", "(x+y)/x", "2", "refuted"),
    _case("R16", "rational", "(x+y)/x", "1+y/x", "conditional"),
    # radical and domain-restricted identities
    _case(
        "D01", "radical", "sqrt(x**2)", "x", "refuted", None, "|x| = x fails on negative reals"
    ),
    _case("D02", "radical", "sqrt(x**2)", "x", "valid", _a(nonneg=("x",))),
    _case("D03", "radical", "sqrt(x**2)", "x", "valid", _a(pos=("x",))),
    _case(
        "D04",
        "radical",
        "sqrt(x**2)",
        "x",
        "refuted",
        _a(nonzero=("x",)),
        "nonzero does not exclude negative values",
    ),
    _case("D05", "radical", "sqrt(x)*sqrt(x)", "x", "conditional"),
    _case("D06", "radical", "sqrt(x)*sqrt(x)", "x", "valid", _a(nonneg=("x",))),
    _case("D07", "radical", "(sqrt(x))**2", "x", "conditional"),
    _case("D08", "radical", "sqrt(x*y)", "sqrt(x)*sqrt(y)", "conditional"),
    _case("D09", "radical", "sqrt(x*y)", "sqrt(x)*sqrt(y)", "valid", _a(nonneg=("x", "y"))),
    _case("D10", "radical", "sqrt(x**2+1)", "x", "refuted"),
    _case(
        "D11",
        "radical",
        "sqrt(4*x**2)",
        "2*x",
        "refuted",
        None,
        "restricted to the nonnegative half-line",
    ),
    _case("D12", "radical", "sqrt(x**4)", "x**2", "valid"),
    _case("D13", "radical", "sqrt(x**2)", "-x", "valid", _a(neg=("x",))),
    # exp / log: identities whose validity depends on positivity
    _case("L01", "log_exp", "log(exp(x))", "x", "valid"),
    _case("L02", "log_exp", "exp(log(x))", "x", "conditional"),
    _case("L03", "log_exp", "exp(log(x))", "x", "valid", _a(pos=("x",))),
    _case("L04", "log_exp", "log(x*y)", "log(x)+log(y)", "conditional"),
    _case("L05", "log_exp", "log(x*y)", "log(x)+log(y)", "valid", _a(pos=("x", "y"))),
    _case("L06", "log_exp", "log(x**2)", "2*log(x)", "conditional"),
    _case("L07", "log_exp", "log(x**2)", "2*log(x)", "valid", _a(pos=("x",))),
    _case("L08", "log_exp", "log(x/y)", "log(x)-log(y)", "valid", _a(pos=("x", "y"))),
    _case("L10", "log_exp", "exp(x)*exp(y)", "exp(x+y)", "valid"),
    _case("L11", "log_exp", "log(x+y)", "log(x)+log(y)", "refuted"),
    _case("L12", "log_exp", "log(x+1)", "log(x)", "refuted"),
    _case("L13", "log_exp", "exp(log(x**2))", "x**2", "conditional"),
    _case("L14", "log_exp", "exp(log(x**2))", "x**2", "valid", _a(nonzero=("x",))),
    _case("L15", "log_exp", "log(exp(x)+1)", "log(exp(x))+1", "refuted"),
    # trigonometric identities and non-identities
    _case("T01", "trig", "sin(x)**2+cos(x)**2", "1", "valid"),
    _case("T02", "trig", "sin(2*x)", "2*sin(x)*cos(x)", "valid"),
    _case("T03", "trig", "cos(2*x)", "cos(x)**2-sin(x)**2", "valid"),
    _case("T04", "trig", "sin(x+y)", "sin(x)*cos(y)+cos(x)*sin(y)", "valid"),
    _case("T05", "trig", "sin(x)**2", "1-cos(x)**2", "valid"),
    _case("T06", "trig", "sin(x+y)", "sin(x)+sin(y)", "refuted"),
    # multi-variable conditional identities and counterexamples
    _case("M01", "mulvar", "(x**2-y**2)/(x-y)", "x+y", "conditional"),
    _case("M02", "mulvar", "(x**3-y**3)/(x-y)", "x**2+x*y+y**2", "conditional"),
    _case("M03", "mulvar", "x/(x+y)", "1-y/(x+y)", "conditional"),
    _case("M04", "mulvar", "(x*y)/x", "y", "conditional"),
    _case("M05", "mulvar", "sqrt(x**2*y**2)", "x*y", "refuted"),
    _case("M06", "mulvar", "1/(x+y)+1/(x-y)", "2*x/(x**2-y**2)", "conditional"),
    _case("M07", "mulvar", "(x+y)**2/(x+y)", "x+y", "conditional"),
    _case("M08", "mulvar", "(x**2-y**2)/(x-y)", "x+y", "valid", _a(excluded=("x-y",))),
    _case("M09", "mulvar", "(x+y)**2/(x+y)", "x+y", "valid", _a(excluded=("x+y",))),
    _case("M10", "mulvar", "x**2+y**2", "(x+y)**2", "refuted"),
)
