import json
from dataclasses import replace

import pytest

from blackstar.composition import Invalid, parse
from blackstar.composition import derivations as d
from blackstar.sentinel_v3 import Derivation, Outcome, Report, verify_derivation


@pytest.mark.parametrize(
    "source",
    ["(x+2)*(x-5)", "(a-2)**2", "(4/3-1/4)*y", "(x+3)-(x+3)", "(x*0)+5", "(1+3)*(w+2)"],
)
def test_checked_paths(source):
    for method in ("outer", "compact", "inner"):
        r = d.search(source, method, assumption="nonzero")
        assert r.outcome == "VERIFIED" and d.normal(parse(r.result))
        assert 0 < r.calls <= r.limits.calls and r.nodes <= r.limits.nodes
        assert not r.obligations and r.context.nonzero == tuple(parse(source).variables)
        proof = Derivation(
            d.OPERATION, r.source, tuple(r.attempts[i].step for i in r.path), r.context
        )
        assert verify_derivation(proof).outcome == Outcome.VERIFIED
        assert all(a.accepted for a in r.attempts)
        assert not json.loads(json.dumps(r.record()))["failures"]


def test_operation_provenance_and_equality_are_separate_gates():
    start = parse("x*(3-4)")
    ctx = d.context(start)
    action = d.moves(start)[0]
    assert d.check_move(start, action, ctx).accepted
    forged = d.check_move(start, replace(action, rule="fold"), ctx)
    assert (
        not forged.accepted and not forged.legal and forged.report.outcome == Outcome.VERIFIED
    )
    wrong = d.check_move(start, replace(action, result=parse("x")), ctx)
    assert not wrong.accepted and wrong.report.outcome == Outcome.CONTRADICTED
    assert not d.check_move(start, replace(d.moves(start)[1], address=(True,)), ctx).legal
    with pytest.raises(Invalid):
        d.at(start, (0, 1))


def test_calls_and_nodes_limit_failed_attempts_and_no_verifier_bypass(monkeypatch):
    real = d.verify_step
    calls = []

    def unresolved(step, domain):
        calls.append(step)
        return Report(Outcome.INCONCLUSIVE, "step", "scope", obligations=("independent check",))

    monkeypatch.setattr(d, "verify_step", unresolved)
    proof = d.search("(x+2)*(5+3)", limits=d.Limits(10, 2))
    assert len(calls) == proof.calls == 2 and proof.nodes == 1
    assert proof.outcome == "INCONCLUSIVE" and proof.result is None
    assert proof.record()["failures"] == {"INCONCLUSIVE": 2}
    assert proof.attempts[0].report.obligations and proof.obligations
    monkeypatch.setattr(d, "verify_step", real)
    result = d.search("(x+2)*(5+3)", limits=d.Limits(1, 12))
    assert result.nodes == result.calls == 1 and result.outcome == "INCONCLUSIVE"
    assert d.search("(x+2)*(5+3)", limits=d.Limits(12, 1)).calls == 1


def test_budget_is_not_a_proof_or_a_truth_decision():
    problem = "((x+13)*(x-11))*(15-3)"
    short = d.search(problem, "outer", d.Limits(10, 12))
    assert short.outcome == "INCONCLUSIVE" and short.result is None
    assert short.reason == "node budget exhausted"
    assert d.search(problem, "compact", short.limits).outcome == "VERIFIED"
    assert d.search("x+(1000000000*2)").outcome == "INCONCLUSIVE"
    assert d.search("x**2").outcome == "UNCHANGED"
    with pytest.raises(ValueError):
        d.Limits(True, 2)
    with pytest.raises(ValueError):
        d.Limits(33, 2)


@pytest.mark.parametrize(
    "source,outcome",
    [
        ("x*x+", "MALFORMED"),
        ("1/0+x", "MALFORMED"),
        ("x/x", "UNSUPPORTED"),
        ("x**3", "UNSUPPORTED"),
        ("x+z", "UNSUPPORTED"),
        ("__import__('sys')", "UNSUPPORTED"),
        ("1+3", "UNSUPPORTED"),
    ],
)
def test_explicit_refusal(source, outcome):
    r = d.search(source)
    assert r.outcome == outcome and r.calls == 0 and r.result is None
    assert d.search("x+1", assumption="arbitrary").outcome == "UNSUPPORTED"


def test_ranker_cannot_supply_an_expression_or_bypass_calls():
    text = "(x+3)*(7-4)"
    with pytest.raises(ValueError):
        d.search(text, "learned", rank=lambda e, a: [float("nan")] * len(a))
    with pytest.raises(ValueError):
        d.search(text, "learned", rank=lambda e, a: [])
    with pytest.raises(ValueError):
        d.search(text, "learned")
    r = d.search(text, "learned", rank=lambda e, a: [0.0] * len(a))
    assert r.calls == len(r.path) > 0 and r.path == d.search(text).path
