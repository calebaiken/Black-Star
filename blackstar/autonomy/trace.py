"""A local, bounded explanation of learned derivative instructions, with separate verification."""

from ..composition.expressions import Invalid, Unsupported
from ..generalization.interfaces import Query, derivative_claim
from ..sentinel_v3 import check
from ..sentinel_v3.types import Refusal
from . import calculus, traversal
from .reach import Upward

NAMES = ("stop", "sum", "difference", "product", "power")


def explain(reader, text, domain="real", *, schedule="sweep"):
    """Inspect the reader without reference labels or deterministic replacement instructions.

    This API is for the CPU experiment and trusted local model objects. It
    accepts one bounded string, never an externally supplied symbolic program.
    """
    if type(text) is not str or type(domain) is not str:
        raise TypeError("expected a polynomial string and domain")
    if not isinstance(reader, Upward):
        raise TypeError("a scalar upward reader is required")
    if schedule not in {"sweep", "fixed"}:
        raise ValueError("use sweep or fixed")
    if len(text) > 256 or domain not in ("real", "nonzero"):
        raise Unsupported("expected a bounded real or nonzero derivative request")
    output = {
        "source": text,
        "domain": domain,
        "schedule": schedule,
        "training_rounds": reader.rounds,
        "learned": ["expansion", "rule", "left dependency", "right dependency"],
        "supplied": [
            "AXIOM occurrence tree",
            "local derivative library",
            "exact Laurent arithmetic",
        ],
        "instructions": [],
        "answer": None,
        "verification": None,
    }
    try:
        query = calculus.request(text, domain)
    except (Invalid, Unsupported, calculus.Obligation, calculus.Undefined):
        response = calculus.propose(text, domain, [])
        return output | {k: v for k, v in response.items() if k != "program"}
    if query.divide:
        output["supplied"].append("outer quotient by the independent variable")
    item = {"text": text, "domain": domain}
    (program,) = traversal.predict(reader, [item], scheduled=schedule == "sweep")
    result = calculus.propose(text, domain, program)
    output.update(
        answer=result["answer"], status=result["status"], height=query.expression.depth - 1
    )
    for (index, a, b, expr), (expand, rule, left, right) in zip(
        calculus.operators(query.expression), program, strict=True
    ):
        output["instructions"].append(
            {
                "site": index,
                "subtree": expr.render(),
                "expand": bool(expand),
                "instruction": NAMES[rule],
                "operands": [
                    {"index": child, "role": role, "differentiate": bool(active)}
                    for (role, _), child, active in zip(
                        expr.operands, (a, b), (left, right), strict=True
                    )
                ],
            }
        )
    if result["answer"] is not None:
        try:
            claim = derivative_claim(Query("diff " + text, domain), result["answer"])
            report = check(claim)
        except (Refusal, ValueError):
            output["verification"] = {
                "outcome": "UNSUPPORTED",
                "detail": "verification scope exceeded",
            }
        else:
            output["verification"] = report.to_dict()
    return output
