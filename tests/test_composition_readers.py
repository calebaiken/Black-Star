from fractions import Fraction as Q

import pytest
import torch

from blackstar.composition.arithmetic import (
    CONDITIONS,
    SingleUnit,
    controls,
    intervention,
    margins,
    rational_forward,
)
from blackstar.composition.design import Study
from blackstar.composition.expressions import Unsupported
from blackstar.composition.readers import (
    Reading,
    build_reader,
    constrain,
    copy_roles,
    encode,
    exact_reader,
    render,
    scope,
    solver,
)
from blackstar.generalization.grading import coefficients
from blackstar.generalization.interfaces import Fields
from blackstar.nano import prompt_ids

PLAN = Study("algebra").configuration()


def test_smoke_answers_from_independent_routes():
    test = Study("algebra").data("smoke", "test")["algebra"]
    for groups in test.values():
        for row in groups:
            for view in row["views"]:
                prompt = view["prompt"]
                assert scope(prompt) == "admitted"
                roles = copy_roles(prompt, view["tags"])
                assert roles.complete
                assert exact_reader(prompt) == Reading(roles.fields, roles.shift, roles.product)
                scores = torch.nn.functional.one_hot(torch.tensor(view["tags"]), 5).float()
                assert constrain(prompt, scores) == roles
                assert render(roles) == view["answer"]
                symbolic = coefficients(solver(prompt), view["name"], "real")
                assert symbolic == coefficients(view["answer"], view["name"], "real")
                assert symbolic is not None


def test_scope_and_failures_are_explicit():
    assert scope("diff x/(1+x)") == "unsupported"
    assert scope("diff 4*(x+)**3") == "malformed"
    assert scope("diff y**2+2*x") == "unsupported"
    assert scope("diff x**2") == "admitted"
    assert scope(None) == "malformed"
    with pytest.raises(Unsupported):
        exact_reader("diff x**2")
    t = "diff (340)*z**2+(125)"
    empty = copy_roles(t, [0] * len(prompt_ids(t)))
    assert render(empty) is None
    assert constrain("diff x**2", torch.zeros(len(prompt_ids("diff x**2")), 5)) is None
    assert render(Reading(Fields(Q(3), Q(38), Q(2), "y"), 0, 0)) is None
    with pytest.raises(ValueError):
        copy_roles(t, [1, 2])
    with pytest.raises(ValueError):
        constrain(t, torch.full((len(prompt_ids(t)), 5), torch.nan))


@pytest.mark.parametrize("name", ("raw", "masked", "tree"))
def test_reader_gradient_and_mask(name):
    prompts = ["diff (2456)*x**4+(1234)", "diff (3214)*v**5+(3333)", "diff (-44)*y**3+(1)"]
    model = build_reader(PLAN, name)
    logits = model(*encode(prompts, name))
    assert logits.shape == (3, max(len(prompt_ids(p)) for p in prompts), 5)
    if name == "raw":
        assert not torch.allclose(logits[0], logits[1])
    else:
        torch.testing.assert_close(logits[0], logits[1])
    logits.square().sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in model.parameters())


def test_tree_supplies_commutative_structure():
    model = build_reader(PLAN, "tree")
    prompts = ["diff (3214)*x**3+(1234)", "diff (1234)+x**3*(3214)"]
    logits = model(*encode(prompts, "tree"))
    torch.testing.assert_close(logits[0, [0, -1]], logits[1, [0, -1]])
    torch.testing.assert_close(logits[0, 4], logits[1, -3])
    assert not torch.allclose(logits[0, 4], logits[1, 4])


@pytest.mark.parametrize("operation", CONDITIONS)
def test_arithmetic_ablation_and_rank(operation):
    train = Study("algebra").data("smoke", "development")["units"]["train"]
    x = torch.tensor([r["x"] for r in train], dtype=torch.float32)
    assert len(x.unique(dim=0)) == 640
    assert len(intervention(x, "aligned").unique(dim=0)) == 320
    fit = controls(train)
    assert fit["affine"]["rank"] == 4 and fit["supplied"]["rank"] == 5
    assert fit["supplied"]["coefficients"][-1][0] == pytest.approx(1)
    assert [r[1] for r in fit["affine"]["coefficients"]] == pytest.approx([0, 1, 0, -1])
    for condition in CONDITIONS[operation]:
        m = SingleUnit(operation, condition)
        y = m(x)
        expected = torch.tensor([float(rational_forward(m, v)) for v in x.tolist()])
        torch.testing.assert_close(y, expected, atol=2e-4, rtol=2e-6)
        assert sum(p.numel() for p in m.parameters() if p.requires_grad) == 4
        (y.square().mean() + m.penalty()).backward()
        w = m.multiply if operation == "multiply" else m.add
        assert w.grad.isfinite().all()
        if condition == "degree":
            assert torch.equal(y, m(x * torch.tensor([100, 1, -7, 1])))
            assert not w.grad[[0, 2]].any()


def test_wrong_integers_margins_and_half_ties():
    assert margins(-1.5, -2)["rounded"] == 1
    assert margins(-1.5, -1)["rounded"] == 0
    assert margins(2.5, 2)["tie"] == 1
    assert margins(3.75, 2)["margin"] == -1.25
    assert margins(3.75, 2)["half_distance"] == 0.25
    with pytest.raises(ArithmeticError):
        margins(float("inf"), 3)
