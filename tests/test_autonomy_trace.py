"""Traceability is separate from correctness. No deterministic rescue of a bad plan."""

import json

import pytest
import torch

from blackstar.autonomy.reach import Upward
from blackstar.autonomy.trace import explain
from blackstar.composition.expressions import Unsupported


def fixed_rule(kind):
    model = Upward(1, 3)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.dependency[-1].bias.fill_(-1)
        model.decisions[-1].bias[1 + kind] = 1
    return model


def test_checked_wrong_derivative_and_zero_input_rule():
    reader = fixed_rule(0)
    out = explain(reader, "x*x")
    json.dumps(out)
    assert out["answer"] == "0" and out["verification"]["outcome"] == "CONTRADICTED"
    assert out["instructions"][0]["instruction"] == "stop"
    assert not any(r["differentiate"] for r in out["instructions"][0]["operands"])
    assert explain(reader, "x")["verification"]["outcome"] == "VERIFIED"
    assert explain(reader, "x/x", "nonzero")["answer"] == "0"
    assert explain(reader, "x/x", "nonzero")["verification"]["outcome"] == "VERIFIED"
    bad = explain(fixed_rule(2), "x*x", schedule="fixed")
    assert bad["status"] == "abstain" and bad["verification"] is None


@pytest.mark.parametrize(
    "source,status",
    [
        ("x/0", "domain_violation"),
        ("x/x", "obligation"),
        ("x+", "malformed"),
        ("x**-1", "unsupported"),
        ("x+f(x)", "unsupported"),
        ("x*y", "unsupported"),
    ],
)
def test_decline_out_of_scope_forms(source, status):
    out = explain(fixed_rule(0), source)
    assert out["status"] == status and not out["instructions"]
    assert out["answer"] is out["verification"] is None
    if status == "obligation":
        assert out["requires"] == "require x != 0"


def test_trace_contract():
    reader = fixed_rule(1)
    with pytest.raises(Unsupported):
        explain(reader, "x" * 257)
    with pytest.raises(TypeError):
        explain(reader, [])
    with pytest.raises(TypeError):
        explain(None, "x")
    with pytest.raises(ValueError):
        explain(reader, "x", schedule="infer from labels")
