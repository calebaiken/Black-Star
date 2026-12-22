"""Supplied finite rule library for X. No context encoder calls these functions."""

from ..composition.expressions import Op, Unsupported, parse
from ..composition.readers import Reading, _split, source
from ..generalization.grading import coefficients
from ..generalization.interfaces import Fields


def render(reading):
    """Apply the supplied chain/product identities only to a complete predicted reading."""
    if reading is None or not reading.complete:
        return None
    f = reading.fields
    a, n, b, v = f.coefficient, f.degree, f.offset, f.variable
    if (
        any(x.denominator != 1 or not 0 < abs(x) <= 999 for x in (a, b))
        or n not in (2, 3)
        or reading.shift not in (0, 1)
        or reading.product not in (0, 1)
    ):
        return None
    r = f"5*{v}*{v}" + (f"+{b}" if reading.shift else "")
    common = f"{v}*({r})**{n - 1}"
    if not reading.product:
        return f"{10 * a * n}*{common}"
    bracket = f"{5 * (n + 1)}*{v}*{v}" + (f"+{b}" if reading.shift else "")
    return f"{4 * a}*{common}*({bracket})" + ("" if reading.shift else f"+{4 * b}*{v}")


def exact(prompt):
    """A separate structural control for the registered grammar. Exact algebra is supplied."""
    root = parse(source(prompt))
    if len(root.variables) != 1:
        raise Unsupported("expected one variable")
    (v,) = root.variables

    def quadratic(node, weight):
        return coefficients(node.render(), v, "real") == ((2, weight),)

    product = root.op is Op.MUL and all(x.op is not Op.NUMBER for x in root.children)
    if product:
        head, body = root.children
        if not quadratic(head, 2):
            head, body = body, head
        if not quadratic(head, 2):
            raise Unsupported("unknown outer factor")
        root = body
    shift = root.op is Op.MUL
    if not shift:
        b, root = _split(root, Op.ADD, Op.NUMBER)
    a, power = _split(root, Op.MUL, Op.NUMBER)
    if power.op is not Op.POWER:
        raise Unsupported("missing power")
    h, n = power.children
    if shift:
        b, h = _split(h, Op.ADD, Op.NUMBER)
    if not quadratic(h, 5):
        raise Unsupported("unknown inner form")
    reading = Reading(Fields(a, n.value, b, v), int(shift), int(product))
    if render(reading) is None:
        raise Unsupported("expression outside the experiment")
    return reading
