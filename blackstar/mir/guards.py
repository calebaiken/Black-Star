"""Assumptions, definedness obligations, and a small exact sign theory."""
# ruff: noqa: BLE001, S112, SIM102

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Literal

import sympy as sp

from .nodes import MIRError, Store

Sign = Literal["-", "0", "+"]
GuardKind = Literal[">0", ">=0", "!=0", "<0", "<=0"]


@dataclass(frozen=True, slots=True)
class Assumptions:
    """Real symbols are the default domain; sets refine individual symbols."""

    positive: frozenset[str] = frozenset()
    nonnegative: frozenset[str] = frozenset()
    nonzero: frozenset[str] = frozenset()
    negative: frozenset[str] = frozenset()
    nonpositive: frozenset[str] = frozenset()
    integer: frozenset[str] = frozenset()
    excluded: frozenset[str] = frozenset()  # expression strings assumed defined and != 0

    def __post_init__(self) -> None:
        sets = {
            "positive": self.positive,
            "nonnegative": self.nonnegative,
            "nonzero": self.nonzero,
            "negative": self.negative,
            "nonpositive": self.nonpositive,
            "integer": self.integer,
        }
        if not isinstance(self.excluded, frozenset) or any(
            not isinstance(v, str) for v in self.excluded
        ):
            raise MIRError("excluded must be a frozenset of expression strings")
        for name, value in sets.items():
            if not isinstance(value, frozenset) or any(not isinstance(v, str) for v in value):
                raise MIRError(f"assumption {name} must be a frozenset of names")
        if self.positive & (self.negative | self.nonpositive):
            raise MIRError("contradictory assumptions")
        if self.negative & (self.positive | self.nonnegative):
            raise MIRError("contradictory assumptions")
        if self.nonnegative & self.nonpositive & self.nonzero:
            raise MIRError("contradictory assumptions")

    def possible_signs(self, name: str) -> frozenset[Sign]:
        if name in self.positive:
            return frozenset({"+"})
        if name in self.negative:
            return frozenset({"-"})
        out: set[Sign] = {"-", "0", "+"}
        if name in self.nonnegative:
            out.discard("-")
        if name in self.nonpositive:
            out.discard("+")
        if name in self.nonzero:
            out.discard("0")
        return frozenset(out)

    def describe(self, name: str) -> str:
        tags: list[str] = []
        if name in self.positive:
            tags.append("positive")
        elif name in self.nonnegative:
            tags.append("nonnegative")
        if name in self.negative:
            tags.append("negative")
        elif name in self.nonpositive:
            tags.append("nonpositive")
        if name in self.nonzero:
            tags.append("nonzero")
        if name in self.integer:
            tags.append("integer")
        return (" ".join(tags) + " real") if tags else "real"

    def all_symbols(self) -> frozenset[str]:
        return (
            self.positive
            | self.nonnegative
            | self.nonzero
            | self.negative
            | self.nonpositive
            | self.integer
        )

    def point_ok(self, point: dict[str, Fraction]) -> bool:
        for x in self.positive:
            if x in point and not point[x] > 0:
                return False
        for x in self.nonnegative:
            if x in point and not point[x] >= 0:
                return False
        for x in self.nonzero:
            if x in point and point[x] == 0:
                return False
        for x in self.negative:
            if x in point and not point[x] < 0:
                return False
        for x in self.nonpositive:
            if x in point and not point[x] <= 0:
                return False
        for x in self.integer:
            if x in point and point[x].denominator != 1:
                return False
        return True


@dataclass(frozen=True, slots=True)
class Guard:
    kind: GuardKind
    nid: int

    def __str__(self) -> str:
        return f"{self.nid}{self.kind}"


def _sign_of_value(v: Fraction) -> Sign:
    return "+" if v > 0 else ("-" if v < 0 else "0")


def possible_signs(store: Store, nid: int, assumptions: Assumptions) -> frozenset[Sign]:
    memo: dict[int, frozenset[Sign]] = {}

    def rec(n: int) -> frozenset[Sign]:
        if n in memo:
            return memo[n]
        node = store.get(n)
        op = node.op
        if op == "num":
            out = frozenset({_sign_of_value(node.value)})  # type: ignore[arg-type]
        elif op == "var":
            out = assumptions.possible_signs(str(node.value))
        elif op == "neg":
            out = frozenset(
                {"-" if s == "+" else ("+" if s == "-" else "0") for s in rec(node.args[0])}
            )
        elif op == "add":
            cur: set[Sign] = {"0"}
            for a in node.args:
                aa = rec(a)
                if not aa:
                    memo[n] = frozenset()
                    return frozenset()
                nxt = set()
                for s in cur:
                    for t in aa:
                        if {s, t} == {"+", "-"}:
                            # Opposite signs give no information about magnitudes.
                            nxt.update(("-", "0", "+"))
                            continue
                        total = {"-": -1, "0": 0, "+": 1}[s] + {"-": -1, "0": 0, "+": 1}[t]
                        nxt.add("+" if total > 0 else ("-" if total < 0 else "0"))
                cur = nxt
            out = frozenset(cur)
        elif op == "mul":
            cur = {"+"}
            for a in node.args:
                aa = rec(a)
                if not aa:
                    memo[n] = frozenset()
                    return frozenset()
                nxt = set()
                for s in cur:
                    for t in aa:
                        prod = {"-": -1, "0": 0, "+": 1}[s] * {"-": -1, "0": 0, "+": 1}[t]
                        nxt.add("+" if prod > 0 else ("-" if prod < 0 else "0"))
                cur = nxt
            out = frozenset(cur)
        elif op == "div":
            num, den = node.args
            ns, ds = rec(num), rec(den)
            ds = frozenset(s for s in ds if s != "0")
            if not ns or not ds:
                out = frozenset()
            else:
                vals = set()
                for s in ns:
                    for t in ds:
                        q = {"-": -1, "0": 0, "+": 1}[s] / {"-": -1, "0": 0, "+": 1}[t]
                        vals.add("+" if q > 0 else ("-" if q < 0 else "0"))
                out = frozenset(vals)
        elif op == "pow":
            base = rec(node.args[0])
            k = int(node.value)  # type: ignore[arg-type]
            if k == 0:
                out = frozenset({"+"})
            elif k > 0:
                vals = set()
                for s in base:
                    if s == "0":
                        vals.add("0")
                    elif s == "+":
                        vals.add("+")
                    else:
                        vals.add("+" if k % 2 == 0 else "-")
                out = frozenset(vals)
            else:
                vals = set()
                for s in base:
                    if s == "0":
                        continue
                    sign = "+" if (s == "+" or (-k) % 2 == 0) else "-"
                    vals.add(sign)
                out = frozenset(vals)
        elif op == "sqrt":
            arg = rec(node.args[0])
            if not arg or arg == frozenset({"-"}):
                out = frozenset()
            elif arg == frozenset({"0"}):
                out = frozenset({"0"})
            elif arg == frozenset({"+"}):
                out = frozenset({"+"})
            elif arg & {"+", "0"}:
                out = frozenset({"+"} | ({"0"} if "0" in arg else set()))
            else:
                out = frozenset()
        elif op == "log":
            arg = rec(node.args[0])
            out = frozenset({"-", "0", "+"}) if arg & {"+"} else frozenset()
        elif op == "exp":
            out = frozenset({"+"})
        elif op in {"sin", "cos"}:
            out = frozenset({"-", "0", "+"})
        else:
            raise MIRError(f"no sign rule for {op}")
        memo[n] = out
        return out

    return rec(nid)


def required_guards(store: Store, nid: int) -> frozenset[Guard]:
    """All definedness obligations of the expression, including subterms."""
    memo: dict[int, frozenset[Guard]] = {}

    def rec(n: int) -> frozenset[Guard]:
        if n in memo:
            return memo[n]
        node = store.get(n)
        out: set[Guard] = set()
        for a in node.args:
            out |= rec(a)
        if node.op == "div":
            out.add(Guard("!=0", node.args[1]))
        elif node.op == "sqrt":
            out.add(Guard(">=0", node.args[0]))
        elif node.op == "log":
            out.add(Guard(">0", node.args[0]))
        elif node.op == "pow":
            k = int(node.value)  # type: ignore[arg-type]
            if k <= 0:
                out.add(Guard("!=0", node.args[0]))
        memo[n] = frozenset(out)
        return memo[n]

    return rec(nid)


def guard_implied(store: Store, guard: Guard, assumptions: Assumptions) -> bool:
    signs = possible_signs(store, guard.nid, assumptions)
    if signs and _kind_ok(guard.kind, signs):
        return True
    if guard.kind == "!=0":
        target = store.get(guard.nid).sexp
        from .nodes import parse as _parse  # local import to avoid a cycle at module load

        for text in assumptions.excluded:
            try:
                nid = _parse(store, text)
            except MIRError:
                continue
            if store.get(nid).sexp == target:
                return True
        node = store.get(guard.nid)
        if node.op == "mul" and all(
            guard_implied(store, Guard("!=0", a), assumptions) for a in node.args
        ):
            return True
        if node.op == "pow" and int(node.value) != 0:  # type: ignore[arg-type]
            if guard_implied(store, Guard("!=0", node.args[0]), assumptions):
                return True
        if node.op == "neg" and guard_implied(store, Guard("!=0", node.args[0]), assumptions):
            return True
        if node.op == "div" and (
            guard_implied(store, Guard("!=0", node.args[0]), assumptions)
            and guard_implied(store, Guard("!=0", node.args[1]), assumptions)
        ):
            return True
        return _factored_nonzero(store, guard.nid, assumptions)
    return False


def _factored_nonzero(store: Store, nid: int, assumptions: Assumptions) -> bool:
    """Prove ``expr != 0`` by exact factorization against excluded factors.

    Sound definedness reasoning: a product of known nonzero factors is
    nonzero.  The expression is factored exactly; every non-numeric factor
    must match (up to sign) an excluded expression or be an integer power of
    one.  If factorization does not separate the expression into known
    nonzero factors, return False rather than guessing.
    """
    from .nodes import parse as _parse

    node = store.get(nid)
    if node.op == "num":
        return node.value != 0
    if node.size > 48 or not assumptions.excluded:
        return False
    try:
        expr = to_sympy(store, nid, assumptions=assumptions)
        if not expr.free_symbols:
            return expr.is_finite is True and expr.is_zero is False
        factored = sp.factor(expr)
        if factored == 0:
            return False
        factors = list(factored.args) if isinstance(factored, sp.Mul) else [factored]
        excluded: list[sp.Expr] = []
        for text in assumptions.excluded:
            try:
                prior = to_sympy(store, _parse(store, text), assumptions=None)
            except Exception:
                continue
            excluded.append(prior)
            try:
                ratio = sp.cancel(prior / expr)
                if ratio.is_number and ratio.is_finite is True and ratio.is_zero is False:
                    return True
            except Exception:
                continue
        if not excluded:
            return False
        for factor in factors:
            coeff, rest = factor.as_coeff_Mul()
            if rest.is_Number:
                if rest == 0:
                    return False
                continue
            if coeff == 0:
                return False
            unit = rest.base if isinstance(rest, sp.Pow) and rest.exp.is_Integer else rest
            matched = False
            for prior in excluded:
                try:
                    if sp.cancel(unit - prior) == 0 or sp.cancel(unit + prior) == 0:
                        matched = True
                        break
                except Exception:
                    if sp.simplify(unit - prior) == 0 or sp.simplify(unit + prior) == 0:
                        matched = True
                        break
            if not matched:
                return False
        return True
    except Exception:
        return False


def _kind_ok(kind: GuardKind, signs: frozenset[Sign]) -> bool:
    if kind == ">0":
        return signs == frozenset({"+"})
    if kind == ">=0":
        return signs.issubset({"+", "0"})
    if kind == "!=0":
        return signs.issubset({"+", "-"})
    if kind == "<0":
        return signs == frozenset({"-"})
    if kind == "<=0":
        return signs.issubset({"-", "0"})
    return False


def undischarged_guards(store: Store, nid: int, assumptions: Assumptions) -> frozenset[Guard]:
    return frozenset(
        g for g in required_guards(store, nid) if not guard_implied(store, g, assumptions)
    )


def guard_label(store: Store, guard: Guard) -> str:
    return f"{store.render(guard.nid)} {guard.kind}"


# -- SymPy interop used for exact identity checking and point evaluation ---


def sympy_symbol(name: str, assumptions: Assumptions | None = None) -> sp.Symbol:
    A = assumptions or Assumptions()
    kw = {
        "real": True,
        "positive": name in A.positive,
        "negative": name in A.negative,
        "nonzero": name in A.nonzero,
        "nonnegative": name in A.nonnegative,
        "nonpositive": name in A.nonpositive,
        "integer": name in A.integer,
    }
    # SymPy forbids some redundant combinations in assumptions; drop implied flags
    if kw["positive"]:
        kw["nonnegative"] = False
        kw["nonzero"] = False
    if kw["negative"]:
        kw["nonpositive"] = False
        kw["nonzero"] = False
    if kw["negative"] or kw["positive"]:
        kw["real"] = True
    return sp.Symbol(name, **{k: True for k, v in kw.items() if v})


def to_sympy(
    store: Store,
    nid: int,
    cache: dict[int, sp.Expr] | None = None,
    assumptions: Assumptions | None = None,
) -> sp.Expr:
    memo = cache if cache is not None else {}

    def rec(n: int) -> sp.Expr:
        if n in memo:
            return memo[n]
        node = store.get(n)
        op = node.op
        if op == "num":
            val = sp.Rational(node.value.numerator, node.value.denominator)  # type: ignore[union-attr]
        elif op == "var":
            val = sympy_symbol(str(node.value), assumptions)
        elif op == "add":
            val = sp.Add(*(rec(a) for a in node.args))
        elif op == "mul":
            val = sp.Mul(*(rec(a) for a in node.args))
        elif op == "neg":
            val = -rec(node.args[0])
        elif op == "div":
            val = rec(node.args[0]) / rec(node.args[1])
        elif op == "pow":
            val = rec(node.args[0]) ** int(node.value)  # type: ignore[arg-type]
        elif op == "sqrt":
            val = sp.sqrt(rec(node.args[0]))
        elif op == "log":
            val = sp.log(rec(node.args[0]))
        elif op == "exp":
            val = sp.exp(rec(node.args[0]))
        elif op == "sin":
            val = sp.sin(rec(node.args[0]))
        elif op == "cos":
            val = sp.cos(rec(node.args[0]))
        else:
            raise MIRError(f"no sympy conversion for {op}")
        memo[n] = val
        return val

    return rec(nid)


def real_number(expr: sp.Expr, point: dict[str, Fraction], digits: int = 40) -> sp.Expr | None:
    """Return a non-real-flagged value at a rational point, or None."""
    subs = {
        sym: sp.Rational(point[sym.name].numerator, point[sym.name].denominator)
        for sym in expr.free_symbols
        if sym.name in point
    }
    try:
        val = expr.subs(subs)
        if val.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return None
        if val.is_real is False:
            return None
        if val.free_symbols:
            return None
        if val.is_Rational:
            return val
        nval = sp.N(val, digits)
        if nval.is_real is False or nval.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
            return None
        return nval
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def guard_status_at(
    store: Store, guard: Guard, point: dict[str, Fraction], cache: dict[int, sp.Expr]
) -> bool | None:
    """True/False/None (undefined or numerically ambiguous) at a rational point."""
    expr = to_sympy(store, guard.nid, cache)
    val = real_number(expr, point)
    if val is None:
        return None
    if val.is_Rational:
        if guard.kind == ">0":
            return bool(val > 0)
        if guard.kind == ">=0":
            return bool(val >= 0)
        if guard.kind == "!=0":
            return bool(val != 0)
        if guard.kind == "<0":
            return bool(val < 0)
        if guard.kind == "<=0":
            return bool(val <= 0)
    num = sp.N(val, 40)
    eps = sp.Float("1e-30")
    if guard.kind == ">0":
        return bool(num > eps) if abs(num) > eps else None
    if guard.kind == ">=0":
        return bool(num >= -eps) if abs(num) > eps else None
    if guard.kind == "!=0":
        return bool(abs(num) > eps) if abs(num) > eps else None
    if guard.kind == "<0":
        return bool(num < -eps) if abs(num) > eps else None
    if guard.kind == "<=0":
        return bool(num <= eps) if abs(num) > eps else None
    return None
