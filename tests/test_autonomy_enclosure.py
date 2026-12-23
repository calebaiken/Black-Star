"""Positive, negative and rounding controls for the post-fit ideal-network check."""

from decimal import Decimal, localcontext
from itertools import pairwise, product

import pytest
import torch
from torch import nn

from blackstar.autonomy.enclosure import (
    ONE,
    Affine,
    Network,
    certify,
    contexts,
    kinds,
    propagate,
    sigmoid,
    tanh,
)
from blackstar.autonomy.reach import Upward
from blackstar.composition.expressions import Op


@pytest.mark.parametrize("n", [0, 1, ONE // 7, 2 * ONE, 40 * ONE - 1, 40 * ONE, 500 * ONE])
def test_nonlinear_bounds_against_high_precision(n):
    for value in (-n, n):
        with localcontext() as ctx:
            ctx.prec = 135
            x = Decimal(value) / ONE
            a, b = sigmoid(value)
            assert 0 <= a <= ONE / (1 + (-x).exp()) <= b <= ONE
            lo, hi = tanh(value, value)
            assert lo <= ONE * (2 / (1 + (-2 * x).exp()) - 1) <= hi


def test_affine_outward_bounds_include_extreme_signs_and_subnormals():
    layer = nn.Linear(3, 1)
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[-0.5, 2.0, 2.0**-149]]))
        layer.bias.fill_(0.25)
    bounds = Affine(layer)
    # -1/2 times [0,1], twice [1,2] and a strictly positive subnormal.
    assert bounds(((0, ONE), (ONE, 2 * ONE), (ONE, ONE))) == (
        (7 * ONE // 4, 17 * ONE // 4 + 1),
    )
    with pytest.raises(ValueError):
        bounds(((0, 1),) * 2)
    with pytest.raises(ValueError):
        bounds(((2, 1),) * 3)
    with pytest.raises(ValueError):
        Affine(layer.double())


def test_box_encloses_samples_and_respects_ties():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        neural = Upward(3, 8)
    box = Network(neural.dependency)
    for k in Op:
        ((a, b),) = box.bound(kinds(k), (0, 2 * ONE), splits=7)
        test = torch.tensor([(*kinds(k), i / 32) for i in range(65)], dtype=torch.float64)
        actual = neural.dependency.double()(test)
        assert a <= actual.min() * ONE <= actual.max() * ONE <= b
    with pytest.raises(ValueError):
        box.bound(kinds(Op.ADD), (0, ONE), splits=17)


@torch.no_grad()
def handwired():
    """Separated Boolean gates in the actual tanh architecture, not trained evidence."""
    reader = Upward(3, 7)
    for t in reader.parameters():
        t.zero_()
    first, middle, out = reader.dependency[::2]
    first.weight[0, [2, -1]] = 10
    first.bias[0] = -5
    middle.weight[0, 0] = 1
    out.weight[0, 0] = 10
    first, middle, out = reader.decisions[::2]
    middle.weight.copy_(torch.eye(7))
    first.weight[0, -1] = 10
    first.bias[0] = -15
    # A dependent non-leaf base, excluding direct powers of the variable.
    first.weight[1, [-1, 6, 9]] = torch.tensor([10.0, 20.0, -15.0])
    first.bias[1] = -25
    out.weight[0, :2] = 1
    out.bias[0] = 0.5
    first.weight[2, -1] = -10
    first.bias[2] = 5
    out.weight[1, 2] = 2
    for k in (3, 4, 5, 6):
        first.weight[k, k] = 10
        first.bias[k] = -5
        out.weight[k - 1, k] = 1
    return reader


def test_sufficient_conditions_distinguish_typed_execution_from_exact_decisions():
    reader = handwired()
    proved = certify(reader)["all_bases"]
    assert proved["canonical"] == proved["typed_execution"] == proved["bindings"] == 3
    assert not proved["unresolved"]
    with torch.no_grad():
        reader.decisions[-1].bias[1] = -10
    relaxed = certify(reader)["all_bases"]
    assert relaxed["canonical"] == 0 and relaxed["typed_execution"] == 3
    with torch.no_grad():
        reader.decisions[-1].weight[0].zero_()
        reader.decisions[-1].bias[0] = 0
    tied = certify(reader)["all_bases"]
    assert tied["expansion"] == tied["typed_execution"] == 0


def test_dependency_signs_cover_the_restricted_and_full_grammars():
    model = handwired()
    for restricted, h in product([True, False], [1, 2]):
        states = propagate(Network(model.dependency), h, restricted)[-1]
        choices = list(contexts(states, restricted))
        assert ((Op.POWER, False) in states) != restricted
        assert (Op.POWER, (Op.VARIABLE, True), (Op.NUMBER, False)) in choices
        assert all(
            b < ONE // 2 if not active else a > ONE // 2
            for (_, active), (a, b) in states.items()
        )


def test_concrete_witness_uses_only_in_radius_decisions():
    from blackstar.autonomy.calculus import structural
    from blackstar.autonomy.enclosure import concrete
    from blackstar.composition.expressions import parse
    from examples.check_autonomy_enclosures import examples

    model = handwired()
    sources = examples()
    assert sources == sorted(set(sources), key=lambda x: (len(x), x))
    small = parse("(x+2)**2*(3-3)")
    assert concrete(model, small) == structural(small)
    with pytest.raises(ValueError):
        concrete(model, parse("x+(x+(x+(x+2)))"))
    with torch.no_grad():
        model.decisions[-1].weight[0].zero_()
        model.decisions[-1].bias[0] = 0
    assert concrete(model, small) is None


def test_concrete_witness_records_the_existing_string_verdict():
    from blackstar.autonomy.pointers import predict
    from examples.check_autonomy_enclosures import witness

    model = handwired()
    case = {"text": "(2+3)*x", "domain": "real"}
    with torch.no_grad():
        model.decisions[-1].bias[1] = -10
    record = witness(model, case, predict(model, [case])[0])
    assert record["verified_native"] == "VERIFIED"
    assert record["agreement"] and record["canonical_counterexample"]
    assert not record["execution_counterexample"]


@pytest.mark.parametrize(
    "magnitude", ["0", "1e-60", "0.123456789", "3.5", "30", "63.999", "64", "83"]
)
def test_independent_logistic_enclosure(magnitude):
    from examples.review_autonomy_regions import logistic

    with localcontext() as ctx:
        ctx.prec = 140
        for sign in ("", "-"):
            t = Decimal(sign + magnitude)
            lo, hi = logistic(t)
            assert 0 <= lo <= 1 / (1 + (-t).exp()) <= hi <= 1
            assert hi - lo < Decimal("1e-11")


def test_directed_partition_union_and_message_closure():
    from examples.review_autonomy_regions import ZERO, check, partition

    left, right = Decimal("-1e-96"), Decimal("0.9")
    splits = list(partition((left, right)))
    assert len(splits) == 16 and splits[0][0] <= left and splits[-1][1] >= right
    assert all(a <= c <= b <= d for (a, b), (c, d) in pairwise(splits))
    reader = handwired()
    candidates = certify(reader)
    assert check(reader, candidates, ZERO)["closed_and_typed"]
    assert check(reader, candidates, Decimal("1e-6"))["closed_and_typed"]
    with torch.no_grad():
        reader.decisions[-1].bias[0] = 10
    failed = check(reader, candidates, ZERO)
    assert not failed["closed_and_typed"] and failed["nonpositive"]
    assert Decimal(failed["margins"]["expansion"]) < 0
    with pytest.raises(ValueError):
        check(reader, candidates, Decimal("-0.01"))
    candidates["all_bases"]["bounds"][-1]["messages"].pop()
    with pytest.raises(ValueError):
        check(reader, candidates, ZERO)
