"""The new evaluator receives the same graph and uses the same trained functions."""

import pytest
import torch

from blackstar.autonomy import pointers, traversal
from blackstar.autonomy.calculus import request
from blackstar.autonomy.reach import Upward
from blackstar.composition.expressions import Expr, Invalid, Unsupported

SAMPLES = [
    {"text": text, "domain": domain}
    for text, domain in [
        ("x", "real"),
        ("(x+2)**3*x-x*x", "real"),
        ("(y+2)*(y+2)", "real"),
        ("((2*2*x)**2-2**3)/x", "nonzero"),
        ("1/3*(z-3)-(2+3)**2", "real"),
    ]
]


def batch(items):
    return traversal.compile_trees([request(**x).expression for x in items])


def test_graph_compiler_matches_aligned_reader_including_padding():
    original = pointers.features(SAMPLES)
    compiled = batch(SAMPLES)
    assert all(torch.equal(a, b) for a, b in zip(original, compiled.dense(), strict=True))
    # No lexical, literal, or variable dependence.
    aliases = [{"text": t, "domain": "real"} for t in ("x**2+2", "u**5+31")]
    for values in batch(aliases).dense():
        assert torch.equal(values[0], values[1])
    with pytest.raises(ValueError):
        traversal.compile_trees([])
    with pytest.raises(ValueError):
        traversal.compile_trees([Expr.variable("x")] * 65)
    with pytest.raises(ValueError):
        traversal.compile_trees(["x"])
    with pytest.raises((Invalid, Unsupported)):
        batch([{"text": "z()", "domain": "real"}])


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_dag_schedule_matches_stabilized_logits(seed, dtype):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Upward(14, 18).to(dtype=dtype)
    deep = "x"
    for _ in range(13):
        deep = f"(2-{deep})"
    items = SAMPLES + [{"text": deep, "domain": "real"}]
    compiled = batch(items)
    assert int(compiled.levels.max()) == 14
    expected = model(*compiled.dense()).detach()
    actual = traversal.bottom_up(model, compiled)
    mask = compiled.slots[..., 0].ne(0)
    tol = 1e-13 if dtype == torch.float64 else 1e-6
    torch.testing.assert_close(actual[mask], expected[mask], rtol=tol, atol=tol)
    assert not actual.requires_grad and actual[~mask].count_nonzero() == 0
    assert traversal.predict(model, items, scheduled=True) == traversal.predict(model, items)
    assert traversal.predict(model, SAMPLES[:1], scheduled=True) == [[]]


def test_no_parent_messages_in_scheduled_upward_path():
    model = pointers.Selector("pointer", rounds=10)
    assert pointers.predict(model, SAMPLES) == traversal.predict(model, SAMPLES)
    with pytest.raises(TypeError):
        traversal.bottom_up(model, batch(SAMPLES))
    reader = Upward(6, 8)
    with torch.no_grad():
        reader.dependency[0].weight.fill_(torch.nan)
    with pytest.raises(ArithmeticError):
        traversal.predict(reader, SAMPLES, scheduled=True)
