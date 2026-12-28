from dataclasses import replace

import pytest
import torch

from blackstar.academy_ii.data import development
from blackstar.academy_ii.holdout import paired
from blackstar.academy_ii.metrics import grade, summarize
from blackstar.academy_ii.predictions import (
    Answer,
    decode_tail,
    fit_controls,
    modular,
    oracle,
    structured,
)
from blackstar.academy_ii.problems import row
from blackstar.generalization.arithmetic import ArithmeticUnits
from blackstar.generalization.interfaces import Fields, Query, exact_parse
from blackstar.nano import T


@pytest.mark.parametrize(
    "raw,outcome",
    [
        (None, "unterminated"),
        ([], "invalid"),
        ([T.PAD], "invalid"),
        ([259], "invalid"),
        (T.encode("12*x**2"), "verified"),
        (T.encode("x*12*x"), "verified"),
        (T.encode("12*x"), "mismatch"),
        (T.encode("x+"), "invalid"),
        (T.encode("12*y**2"), "unsupported"),
        (T.encode("12*x**3/x"), "unsupported"),
        (T.encode("f(x)"), "unsupported"),
        (T.encode("1/0"), "unsupported"),
        (T.encode("x**100"), "unsupported"),
        (T.encode("__import__('os')"), "unsupported"),
        (T.encode("12*x**2#anything"), "invalid"),
        (T.encode("12.*x**2"), "unsupported"),
    ],
)
def test_generated_output_guard(raw, outcome):
    r = row("degree", "diff 4*x**3+91", "12*x**2")
    result = grade(r, decode_tail(raw))
    assert result.outcome == outcome
    assert result.exact == (raw == T.encode(r.answer))


def test_group_metrics_weight_equivalent_examples_once():
    a = row("parameter", "diff 3*x**2+1", "6*x**1")
    b = row("parameter", "diff 3*x**2+2", "6*x**1")
    c = row("parameter", "diff 4*x**2+2", "8*x**1")
    d = row("parameter", "2+3", "5")
    answers = [Answer("6*x"), Answer("x*6"), Answer(None, "abstain"), Answer("2*2")]
    count = summarize([a, b, c, d], answers)["parameter"]
    assert count["verified"] == 2 and count["exact"] == 0
    assert count["prompt_accuracy"] == 0.5 and count["group_accuracy"] == pytest.approx(1 / 3)
    assert count["groups"] == 3 and count["all_correct_groups"] == 1
    assert count["family_macro"] == pytest.approx(1 / 3)
    assert count["families"]["power"]["group_accuracy"] == 0.5
    assert count["abstain"] == 1 and count["mismatch"] == 1
    with pytest.raises(ValueError):
        summarize([a, b, c, d], answers[:-1])


def test_joint_vs_consistent_and_invalid_pairs():
    a = row("parameter", "diff 3*x**2+3", "6*x**1")
    renamed = list(paired(a))[1]

    def pair(values):
        return summarize([a, renamed], values)["rename"]["paired"]

    wrong = pair([Answer("3*x"), Answer("3*y")])
    assert wrong["consistent"] == 1 and wrong["both_correct"] == 0
    invalid = pair([Answer(None, "unterminated")] * 2)
    assert invalid["consistent"] == 0 and invalid["conditional_consistency"] is None
    both = pair([Answer("2*3*x"), Answer("y*6")])
    assert both["both_correct"] == both["consistent"] == 1
    assert pair([Answer("6*x"), Answer("6*x")])["lost"] == 1
    assert pair([Answer("12*x"), Answer("6*y")])["gained"] == 1
    with pytest.raises(ValueError):
        summarize([a, replace(renamed, group="forged")], [Answer("1")] * 2)


@pytest.mark.parametrize(
    "prompt,label",
    [
        ("(3)+(4)", "7"),
        ("21*9", "189"),
        ("solve 5=1+y*2", "2"),
        ("diff 4+z**5*2", "10*z**4"),
        ("diff 8*(x+2)**2", "16*x**1+32"),
        ("integrate 60*x**3 C=0", "15*x**4"),
    ],
)
def test_prompt_only_oracle(prompt, label):
    assert oracle(prompt) == label


def test_structured_control_and_no_parser_fallback(monkeypatch):
    training = [r for r in development() if r.split == "train"]
    controls = fit_controls(training)
    with pytest.raises(ValueError):
        fit_controls(development())
    synthetic = ["diff 44*x**9+3", "diff 2*(x+3)**2"]
    fields = [exact_parse(Query(p, "real")) for p in synthetic]
    positive = structured(fields, controls["product"], True)
    assert positive[0].text == "396*x**8" and positive[1].text is None
    assert Answer.from_record(positive[0].record()) == positive[0]
    monkeypatch.setattr(
        "blackstar.academy_ii.predictions.read_prompts", lambda m, p: [Fields() for _ in p]
    )
    op = ArithmeticUnits()
    with torch.no_grad():
        op.multiply.copy_(torch.tensor([1.0, 1.0, 0.0, 0.0]))
        op.add.copy_(torch.tensor([[0.0], [1.0], [0.0], [-1.0]]))
    result = modular(
        synthetic, {"units": op, "mlp": op, "reader": None, "reader_varied": None}, controls
    )
    assert result["parsed_units"][0].text == "396*x**8"
    assert all(
        x.failure == "abstain" for k, v in result.items() if k.startswith("reader") for x in v
    )
