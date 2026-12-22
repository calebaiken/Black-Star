import json
from fractions import Fraction

import pytest

from blackstar.composition import Expr, Invalid, Op, Unsupported, parse
from blackstar.composition.expressions import locate
from blackstar.generalization.grading import coefficients


def test_typed_source_and_roundtrip():
    src = "  (-14/6)*(x+3)**2-7  "
    tree = locate(src)
    expr = tree.expr
    assert expr.op is Op.SUB
    assert expr.size == 9 and expr.depth == 5
    assert expr.variables == {"x"}
    assert dict(expr.operands)["subtrahend"].value == 7
    num, power = tree.children[0].children
    assert src[num.start : num.end] == "-14/6"
    assert num.expr.value == Fraction(-7, 3)
    assert dict(power.expr.operands)["exponent"] == Expr.number(2)
    assert parse(expr.render()) == Expr.deserialize(expr.serialize()) == expr
    assert coefficients(expr.render(), "x", "real") == (
        (2, Fraction(-7, 3)),
        (1, -14),
        (0, -28),
    )


def test_associativity_renaming_and_noncommuting_slots():
    source = parse("x+(3*y+z)")
    assert source.key() == parse("z+x+y*3").key()
    assert source != parse("z+x+y*3")
    assert parse("x-y").key() != parse("y-x").key()
    assert parse("2**3").key() != parse("3**2").key()
    assert parse("2*(x+5)").key(abstract=True) == parse("(3+u)*11").key(abstract=True)
    assert source.rename({"x": "y", "y": "x"}) == parse("y+(3*x+z)")
    with pytest.raises(Invalid):
        source.rename({"x": "z"})
    with pytest.raises(Invalid):
        source.rename({"a": "b"})
    with pytest.raises(Unsupported):
        source.rename({"x": "z1"})


@pytest.mark.parametrize(
    "text",
    [
        "x**-1",
        "x**0",
        "x**25",
        "(2**24)**24",
        "x**(1/2)",
        "y/x",
        "1/2/3",
        "2**y",
        "0xff",
        "x# hi",
        "3.01",
        "π",
        "a_b",
        "x[1]",
        "x\ny",
        "exec(x)",
        "open(x)",
        "x and y",
        "x//2",
        "x+" * 14 + "x",
        "4" * 256,
    ],
)
def test_outside_support(text):
    with pytest.raises(Unsupported):
        parse(text)


@pytest.mark.parametrize("text", ["1/0", "import os", "", " ", "(x+", "x**", None, True])
def test_invalid(text):
    with pytest.raises(Invalid):
        parse(text)


@pytest.mark.parametrize(
    "record",
    [
        ["var", "xx"],
        ["num", 1, 0],
        ["num", True, 1],
        ["num", 1, 1.0],
        ["num", 1, 10**7],
        ["num", 10**10, 1],
        ["+", ["var", "x"]],
        ["-", ["var", "x"], ["var", "z"], 1],
        ["__import__", "os"],
        [{"k": 1}, 2],
        None,
    ],
)
def test_untrusted_records(record):
    with pytest.raises((Invalid, Unsupported)):
        Expr.deserialize(json.dumps(["axiom-poly-1", record]))


def test_bounded_construction_and_versions():
    with pytest.raises(Invalid):
        Expr.deserialize('["axiom-poly-2",["num",1,1]]')
    with pytest.raises(Invalid):
        Expr.deserialize("[" * 1500 + "]" * 1500)
    with pytest.raises(Invalid):
        Expr(Op.ADD, None, (Expr.number(3),))
    with pytest.raises(Invalid):
        Expr(Op.NUMBER, True)
    # Even a shared subtree must be charged for each use.
    node = Expr.number(2)
    for _ in range(5):
        node = Expr.combine(Op.MUL, node, node)
    with pytest.raises(Unsupported):
        Expr.combine(Op.MUL, node, node)
