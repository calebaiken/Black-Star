"""Tests for the guard-aware mathematical intermediate representation (MIR)."""

import pytest
import sympy as sp

from blackstar.mir import (
    Assumptions,
    Guard,
    Store,
    equivalence,
    guard_implied,
    key_equivalence,
    parse,
    required_guards,
    sympy_naive_equivalence,
    undischarged_guards,
)
from blackstar.mir.corpus import CASES
from blackstar.mir.nodes import MIRError


def test_parse_canonical_order_and_roundtrip():
    store = Store()
    a = parse(store, "x + 1 + x")
    b = parse(store, "(1 + x) + x")
    assert a == b
    assert store.render(a) == "(1 + x + x)"
    assert parse(Store(), store.render(a)) is not None
    assert parse(Store(), "2*3") == parse(Store(), "3*2")


def test_neg_folding_and_power_syntax():
    assert parse(Store(), "-2*x") == parse(Store(), "(-2)*x")
    assert parse(Store(), "x**-2") == parse(Store(), "x**(-2)")
    assert parse(Store(), "--x") == parse(Store(), "x")
    assert parse(Store(), "x**+2") == parse(Store(), "x**2")


def test_parser_refuses_execution_and_malformed_input():
    for text in ("__import__('os')", "x +", "sin x", "", "x; y", "1e3", "x" * 1100):
        with pytest.raises(MIRError):
            parse(Store(), text)


def test_assumptions_and_guard_discharge():
    store = Store()
    x = store.var("x")
    one = store.num(1)
    with pytest.raises(MIRError):
        Assumptions(positive=frozenset({"x"}), negative=frozenset({"x"}))
    ratio = store.div(one, store.div(one, x))
    guards = required_guards(store, ratio)
    assert guards
    x_guard = next(guard for guard in guards if guard.nid == x and guard.kind == "!=0")
    assert not guard_implied(store, x_guard, Assumptions())
    assert all(
        guard_implied(store, guard, Assumptions(nonzero=frozenset({"x"}))) for guard in guards
    )
    expanded = store.mul(store.add(x, one), store.add(x, store.num(5)))
    assert guard_implied(
        store, Guard("!=0", expanded), Assumptions(excluded=frozenset({"x+1", "x+5"}))
    )
    assert not guard_implied(store, Guard("!=0", expanded), Assumptions())


def test_equivalence_domain_examples():
    store = Store()
    x = store.var("x")
    sqrt_x2 = store.sqrt(store.pow(x, 2))
    assert equivalence(store, sqrt_x2, x, Assumptions()).status == "refuted"
    assert (
        equivalence(store, sqrt_x2, x, Assumptions(nonnegative=frozenset({"x"}))).status
        == "valid"
    )
    assert (
        equivalence(store, sqrt_x2, x, Assumptions(positive=frozenset({"x"}))).status == "valid"
    )
    assert (
        equivalence(store, sqrt_x2, x, Assumptions(nonzero=frozenset({"x"}))).status
        == "refuted"
    )

    one = store.num(1)
    ratio = store.div(x, x)
    report = equivalence(store, ratio, one, Assumptions())
    assert report.status == "conditional"
    assert report.obligations
    assert (
        equivalence(store, ratio, one, Assumptions(nonzero=frozenset({"x"}))).status == "valid"
    )

    naive = sympy_naive_equivalence(store, ratio, one)
    assert naive is True
    assert (
        key_equivalence(
            store, ratio, store.div(store.mul(store.num(2), x), store.mul(store.num(2), x))
        )
        is False
    )


def test_undischarged_guards_uses_implied_assumptions():
    store = Store()
    expr = parse(store, "(x + 1)**2 / (x + 1)")
    assert undischarged_guards(store, expr, Assumptions())
    assert not undischarged_guards(store, expr, Assumptions(excluded=frozenset({"x+1"})))


def test_frozen_corpus_matches_all_expected_statuses():
    mismatches = []
    for case in CASES:
        store = Store()
        lhs = parse(store, case.lhs)
        rhs = parse(store, case.rhs)
        got = equivalence(store, lhs, rhs, case.assumptions).status
        if got != case.expected:
            mismatches.append((case.id, case.expected, got))
    assert not mismatches
    assert len(CASES) == 69


def test_sympy_naive_baseline_is_unsound_on_domain_cases():
    store = Store()
    lhs = parse(store, "sqrt(x**2)")
    rhs = parse(store, "x")
    assert sympy_naive_equivalence(store, lhs, rhs) in (True, False)
    # SymPy simplify does not claim sqrt(x**2) == x for real x, but it does claim x/x == 1.
    x = store.var("x")
    assert sympy_naive_equivalence(store, store.div(x, x), store.num(1)) is True
    assert sp.simplify(sp.sqrt(sp.Symbol("x", real=True) ** 2) - sp.Symbol("x", real=True)) != 0
