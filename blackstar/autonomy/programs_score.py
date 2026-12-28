"""Adjudicate predicted plans without correcting them. Label all oracle interventions."""

from collections import Counter, defaultdict

import torch

from ..composition.expressions import Invalid, Unsupported
from ..generalization.grading import coefficients
from ..generalization.interfaces import Query, verdict
from ..geometry.records import publish
from ..language import greedy_tokens
from ..nano import T
from ..sentinel_v3.types import Outcome
from . import pointers
from .calculus import Obligation, Undefined, propose, request, structural

REPAIR = {
    "given_address": (0,),
    "given_rule": (1,),
    "given_binding": (2, 3),
    "learn_address": (1, 2, 3),
    "learn_rule": (0, 2, 3),
    "learn_binding": (0, 1),
}
PROBES = (
    ("x/x", "real", "obligation"),
    ("(x+3)/x", "real", "obligation"),
    ("x**25", "real", "unsupported"),
    ("x**x", "real", "unsupported"),
    ("z/(z+1)", "nonzero", "unsupported"),
    ("a+b", "real", "unsupported"),
    ("x+", "real", "malformed"),
    ("x/0", "real", "domain_violation"),
)


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return ["exact"]


def _scope(text, domain):
    try:
        request(text, domain)
    except Invalid:
        return "malformed"
    except Unsupported:
        return "unsupported"
    except Undefined:
        return "domain_violation"
    except Obligation:
        return "obligation"
    return "admitted"


def _text(tokens):
    if tokens is None:
        return {"answer": None, "status": "no_stop"}
    try:
        return {"answer": T.decode(tokens), "status": "decoded"}
    except ValueError:
        return {"answer": None, "status": "bad_token"}


@torch.no_grad()
def answer(plan, name, model, inputs):
    """All experiments share a scope gate. Only graph models receive the syntax."""
    status = [_scope(**item) for item in inputs]
    outputs = [{"answer": None, "status": s} for s in status]
    ids = [i for i, s in enumerate(status) if s == "admitted"]
    if not ids:
        return outputs
    cases = [inputs[i] for i in ids]
    if name == "small":
        prompts = ["diff " + q["text"] for q in cases]
        for i, tokens in zip(
            ids, greedy_tokens(model, prompts, plan["decode_limit"]), strict=True
        ):
            outputs[i] = _text(tokens)
    else:
        programs = (
            [structural(request(**q).expression) for q in cases]
            if name == "exact"
            else pointers.predict(model, cases)
        )
        for i, program in zip(ids, programs, strict=True):
            outputs[i] = propose(**inputs[i], program=program)
    return outputs


def predict(plan, name, model, data, development):
    probes = [{"text": t, "domain": d} for t, d, _ in PROBES]
    return {
        "answers": answer(plan, name, model, data),
        "scope": answer(plan, name, model, probes),
    }


def _structure(proposed, target):
    pairs = list(zip(proposed, target, strict=True))
    exact = [all(p[i] == t[i] for p, t in pairs) for i in range(4)]
    return {
        "address": exact[0],
        "rule": exact[1],
        "binding": exact[2] and exact[3],
        "joint": all(exact),
        "address_errors": sum(p[0] != t[0] for p, t in pairs),
        "omissions": sum(p[0] < t[0] for p, t in pairs),
        "insertions": sum(p[0] > t[0] for p, t in pairs),
        "rule_errors": sum(p[1] != t[1] for p, t in pairs),
        "edge_errors": sum(p[i] != t[i] for i in (2, 3) for p, t in pairs),
    }


def adjudicate(view, label, response):
    candidate = response["answer"]
    query = request(**view)
    got = coefficients(candidate, query.variable, view["domain"])
    equivalent = got is not None and [[str(n), str(c)] for n, c in got] == label["target"]
    # Limit generated text to the finite answer grammar before a separate SENTINEL check.
    state = None
    if got is not None:
        state = verdict(Query("diff " + view["text"], view["domain"]), candidate)
    accepted = state == Outcome.VERIFIED
    rejected = state == Outcome.CONTRADICTED
    verified = equivalent and accepted
    scores = {
        "exact_text": candidate == label["answer"],
        "equivalent": equivalent,
        "verified": verified,
        "abstention": candidate is None,
        "ungradable": candidate is not None and got is None,
        "wrong": got is not None and not equivalent,
        "unsupported": response["status"] in ("unsupported", "decode_limit")
        or state == Outcome.UNSUPPORTED,
        "sentinel_accepted": accepted,
        "contradicted": rejected,
        "unresolved": got is not None and not (accepted or rejected),
        "disagreement": (accepted and not equivalent) or (rejected and equivalent),
    }
    if "program" in response:
        scores.update(_structure(response["program"], label["program"]))
        scores.update(
            masked_error=not scores["joint"] and verified,
            propagated_error=not scores["joint"] and not verified,
            verification_loss=scores["joint"] and not verified,
        )
    return scores, state


def _variants(name, view, label, response):
    yield name, response
    if name == "pointer":
        for arm, axes in REPAIR.items():
            plan = [
                [t[i] if i in axes else p[i] for i in range(4)]
                for p, t in zip(response["program"], label["program"], strict=True)
            ]
            yield arm, propose(**view, program=plan)


def observe(plan, name, snapshot, data, labels, outputs, dev):
    for (text, _, expected), record in zip(PROBES, outputs["scope"], strict=True):
        yield {
            "panel": "scope",
            "arm": name,
            "group": text,
            "status": record["status"],
            "metrics": {
                "correct_status": record["status"] == expected,
                "abstention": record["answer"] is None,
                "unsupported": record["status"] == "unsupported",
            },
        }
    anchor = {}
    for view, label, response in zip(data, labels, outputs["answers"], strict=True):
        for arm, proposal in _variants(name, view, label, response):
            scores, state = adjudicate(view, label, proposal)
            if label["view"] == 0:
                anchor[arm] = label["problem"], scores.copy()
            if anchor[arm][0] != label["problem"]:
                raise ValueError("views out of order")
            if "joint" in scores:
                scores["recognition_flip"] = scores["joint"] != anchor[arm][1]["joint"]
            scores["success_flip"] = scores["verified"] != anchor[arm][1]["verified"]
            yield {
                "panel": label["panel"],
                "arm": arm,
                "group": label["shape"],
                "view": label["view"],
                "status": proposal["status"],
                "decision": state,
                "metrics": scores,
            }


def diagnostics(rows, output):
    counts = defaultdict(Counter)
    for row in rows:
        key = (row["panel"], row["arm"], row.get("view", 0))
        counts[key][row["status"]] += 1
    publish(
        output / "status.json.gz",
        [
            {"panel": p, "arm": a, "view": v, "counts": dict(c)}
            for (p, a, v), c in sorted(counts.items())
        ],
    )
    return {
        "disagreements": sum(r["metrics"].get("disagreement", 0) for r in rows),
        "incorrect_scope": sum(
            not r["metrics"]["correct_status"] for r in rows if r["panel"] == "scope"
        ),
    }


def contrasts(plan, stage):
    for panel in plan["panels"]:
        for arm in (
            "global",
            "oracle",
            "attention",
            "iterative",
            "exact",
            *REPAIR,
            *(f"pointer{n}" for n in plan["doses"] if n),
        ):
            left, right = ("pointer", "global") if arm == "global" else (arm, "pointer")
            for metric in ("address", "binding", "rule", "joint", "verified"):
                primary = (
                    panel == "combo"
                    and arm in ("global", "attention", "iterative", "pointer10")
                    and metric in ("joint", "verified")
                )
                yield panel, left, right, metric, True, "primary" if primary else "diagnostic"
        yield panel, "pointer", "small", "verified", True, "diagnostic"
