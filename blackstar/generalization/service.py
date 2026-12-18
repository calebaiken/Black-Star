"""Local transfer inference. No final-answer key, benchmark files or training labels needed."""

from ..language import predict
from ..schemas import ContractError
from ..sentinel_v3 import Outcome
from .arithmetic import METHODS, compute
from .dataset import VERSION, development
from .grading import coefficients
from .inference import LIMIT, decode
from .interfaces import Query, context, derivative_claim, exact_arithmetic
from .schedule import NANO, SMALL


def specification(task):
    if task.get("version") != VERSION:
        return {k: task["spec"][k] for k in ("model", "method")}
    method = task["method"]
    if method in SMALL:
        model = "small"
    elif method in NANO:
        model = "baseline" if method == "A_baseline" else "nano"
    elif method in METHODS:
        model = method
    else:
        raise ContractError("unknown transfer method")
    return {
        "model": model,
        "method": method,
        "dataset_version": VERSION,
        "config_sha256": task["config_sha256"],
    }


def evaluate_development(model):
    """Score the decoder only, on versioned public training and validation examples."""
    rows = development()
    answers = predict(model, [r.prompt for r in rows], limit=LIMIT)
    scores = {}
    for row, text in zip(rows, answers):
        s = scores.setdefault(row.split, {"count": 0, "exact": 0, "verified": 0, "invalid": 0})
        observed = coefficients(text, row.variable, row.domain)
        expected = coefficients(row.answer, row.variable, row.domain)
        s["count"] += 1
        s["exact"] += int(text == row.answer)
        s["verified"] += int(observed is not None and observed == expected)
        s["invalid"] += int(observed is None)
    return scores


def verified_derivative(decoder, arithmetic, verify, prompt, domain):
    """Same D → G_nmu → E order as the experiment, with a report for each attempt."""
    query = Query(prompt, domain)
    attempts = []
    abstain = {"route": "abstain", "attempts": attempts, "text": None}
    try:
        context(query)  # Bounded AST, used only to identify the differentiation variable.
    except ValueError:
        return {**abstain, "reason": "unsupported_query"}
    try:
        prediction = decode(decoder, "D_extract", [query])[0]
    except ValueError as exc:
        raise ContractError("prompt exceeds the supplied decoder context") from exc
    fields = prediction.fields
    _, learned = compute(arithmetic, [fields])[0]
    candidates = [("D", prediction.text), ("G_nmu", learned), ("E", exact_arithmetic(fields))]
    for route, text in candidates:
        report = verify(derivative_claim(query, text)) if text else None
        attempts.append({"route": route, "candidate": text, "report": report})
        if report and report["outcome"] == Outcome.VERIFIED:
            return {"text": text, "route": route, "attempts": attempts}
    return {**abstain, "reason": "no_verified_candidate"}
