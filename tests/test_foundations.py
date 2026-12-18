from collections import Counter
from fractions import Fraction

import pytest
import torch
from torch.testing import assert_close

from blackstar.academy import problems
from blackstar.nano import generate, load, prompt_ids, train, training_tensors, verify
from blackstar.sentinel import (
    ENERGY,
    LENGTH,
    MASS,
    ONE,
    TIME,
    VELOCITY,
    DimensionError,
    Quantity,
    equivalent,
    parse,
    same_dimensions,
)
from blackstar.tokenizer import ScientificTokenizer as T


@pytest.mark.parametrize(
    "text", ["", r"\frac{1}{2}mv^2", "∂ψ/∂t = −iℏ∇²ψ\n", "a**2 >= 1.2e-3 # 🪐", "<EOS>"]
)
def test_lossless(text):
    ids = T.encode(text)
    assert all(4 <= i < T.vocab_size for i in ids)
    assert T.decode(ids) == text
    with pytest.raises(ValueError):
        T.decode([T.SEP])


def test_quantity_arithmetic():
    v = Quantity(2, LENGTH) / Quantity(3, TIME)
    assert v == Quantity(Fraction(2, 3), VELOCITY)
    assert Quantity(3, MASS) * v * v == Quantity(Fraction(4, 3), ENERGY)
    with pytest.raises(DimensionError):
        _ = v + Quantity(1, TIME)


def test_dimension_is_necessary_but_insufficient():
    dims = {"m": MASS, "c": VELOCITY, "E": ENERGY}
    assert same_dimensions("E", "2*m*c**2", dims)
    assert not same_dimensions("E", "m*c**3", dims)
    assert not equivalent("2*m*c**2", "m*c**2", dims)
    assert equivalent("m*c**2/2", "c*m*c/2", dims)
    with pytest.raises(DimensionError):
        parse("m+c", dims)


@pytest.mark.parametrize(
    "text",
    [
        "x.__class__",
        "f(x)",
        "x/0",
        "1/x",
        "x**100",
        "x**-1",
        "x**x",
        "(1+x)**12 * (1+x)",
        "y",
        "1#bad",
        "True",
        "0.5",
    ],
)
def test_reject_unsupported_syntax(text):
    with pytest.raises(ValueError):
        parse(text, {"x": ONE})


def test_verifier_states():
    assert verify("x*x+2*x+1", "(x+1)**2") == "verified"
    assert verify("2*x", "3*x") == "mismatch"
    assert verify(None, "0") == "undecodable"
    assert verify("sin(x)", "0") == "unsupported"


@pytest.fixture(scope="module")
def rows():
    return problems()


def test_split_integrity(rows):
    assert len({r.prompt for r in rows}) == len(rows)
    assert Counter(r.split for r in rows) == {
        "train": 1335,
        "test": 225,
        "challenge": 243,
        "extrapolation": 180,
    }
    train_set = {r.family for r in rows if r.split == "train"}
    assert train_set.isdisjoint({r.family for r in rows if r.split == "challenge"})
    assert all(
        "**7+" not in r.prompt and "**8+" not in r.prompt for r in rows if r.split == "train"
    )
    with pytest.raises(ValueError):
        training_tensors(rows, 48)


def test_causal_masking(rows):
    batch = [r for r in rows if r.split == "train"][::100]
    inputs, labels = training_tensors(batch, 48)
    for x, y, r in zip(inputs, labels, batch):
        prefix = prompt_ids(r.prompt)
        assert x[: len(prefix)].tolist() == prefix
        assert (y[: len(prefix) - 1] == -100).all()
        assert y[y != -100].tolist() == T.encode(r.answer) + [T.EOS]
        assert (y[x == T.PAD] == -100).all()


@pytest.mark.parametrize("schedule", ["mixed", "curriculum"])
def test_train_reload_generate(rows, schedule, tmp_path):
    torch.set_num_threads(1)
    config = {"vocab": T.vocab_size, "width": 16, "layers": 1, "heads": 2, "context": 48}
    model, hist = train([r for r in rows if r.split == "train"], 5, 42, config, schedule)
    assert hist[-1]["step"] == 5
    path = tmp_path / "tiny.pt"
    torch.save(
        {"tokenizer": T.VERSION, "config": config, "state_dict": model.state_dict()}, path
    )
    loaded = load(path)
    ids = torch.tensor([prompt_ids("1+2")])
    assert_close(loaded(ids), model(ids))
    assert generate(loaded, ["1+2"]) == generate(model, ["1+2"])
