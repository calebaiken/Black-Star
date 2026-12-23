"""Bound the frozen upward networks. Include small concrete witnesses and a worked example."""

import argparse
import itertools
from collections import Counter
from pathlib import Path

import torch

from blackstar.autonomy.calculus import propose, request, structural
from blackstar.autonomy.enclosure import certify, concrete
from blackstar.autonomy.frozen import restored
from blackstar.autonomy.pointers import predict
from blackstar.composition.expressions import Expr, Op
from blackstar.generalization.grading import coefficients
from blackstar.generalization.interfaces import Query, verdict
from blackstar.geometry.records import publish
from examples.audit_autonomy_groups import fingerprint, values
from examples.repeat_composition import require

EXAMPLE = "x**3*(x+2)**4+5*(x-1)**2"


def examples():
    """Exhaustive operator/leaf-kind shapes of height ≤2, with literal representative 2."""
    two = Expr.number(2)
    x = Expr.variable("x")
    nodes = [two, x]
    for _ in range(2):
        nodes = [two, x] + [
            Expr.combine(op, a, b)
            for op, a, b in itertools.product((Op.ADD, Op.SUB, Op.MUL, Op.POWER), nodes, nodes)
            if op != Op.POWER or b == two
        ]
    # Even a constant-only subtree can occur in a valid query. Supply an outer context.
    texts = {(t if t.variables else Expr.combine(Op.ADD, x, t)).render() for t in nodes[2:]}
    return sorted(texts, key=lambda x: (len(x), x))


def exact(item, actual):
    """Numerical response compared against independent unisolvent rational values."""
    candidate = actual["answer"]
    if not candidate:
        return False
    got = coefficients(candidate, "x", "real")
    return got is not None and values(got) == fingerprint(item["text"])[1]


def witness(model, item, program):
    expr = request(**item).expression
    target = structural(expr)
    real = concrete(model, expr)
    response = propose(**item, program=program)
    same = exact(item, response)
    answer = response["answer"]
    verification = (
        verdict(Query("diff " + item["text"], "real"), answer).value if answer else None
    )
    confirmed = real is not None and real == program
    return {
        "text": item["text"],
        "reference": target,
        "native": response,
        "ideal": real,
        "agreement": confirmed,
        "verified_native": verification,
        "equivalent_native": same,
        "canonical_counterexample": confirmed and program != target,
        "execution_counterexample": confirmed and not same,
    }


def check(model):
    torch.set_num_threads(1)
    bounds = certify(model)
    stats = Counter()
    failures = {}
    texts = examples()
    for start in range(0, len(texts), 32):
        rows = [{"text": text, "domain": "real"} for text in texts[start : start + 32]]
        for item, program in zip(rows, predict(model, rows), strict=True):
            expr = request(**item).expression
            canonical = structural(expr)
            output = propose(**item, program=program)
            correct = exact(item, output)
            stats.update(
                expressions=1, exact_plan=int(program == canonical), correct_answer=int(correct)
            )
            for failure, condition in (
                ("canonical", program != canonical),
                ("execution", not correct),
            ):
                if condition and failure not in failures:
                    sample = witness(model, item, program)
                    if sample["agreement"]:
                        require(
                            bounds["all_bases"][
                                failure if failure == "canonical" else "typed_execution"
                            ]
                            < expr.depth - 1,
                            "concrete contradiction to certificate",
                        )
                        failures[failure] = sample
    demo = {"text": EXAMPLE, "domain": "real"}
    answer = witness(model, demo, predict(model, [demo])[0])
    return {
        "bounds": bounds,
        "small_shapes": dict(stats),
        "failures": failures,
        "example": answer,
    }


def audit(root):
    rows = []
    for stage in ("pilot", "confirm"):
        archive = restored(root, "reach", stage)
        for name, seed in sorted(archive.fits):
            if not name.startswith("upward"):
                continue
            digest = archive.fits[name, seed]["checkpoints"]["last"]["weights_sha256"]
            result = check(archive.model(name, seed))
            rows.append(
                {"stage": stage, "name": name, "seed": seed, "weights_sha256": digest, **result}
            )
            print(
                stage,
                name,
                seed,
                result["small_shapes"],
                [
                    [v[k] for k in ("bindings", "expansion", "canonical", "typed_execution")]
                    for v in (
                        result["bounds"]["dependent_bases"],
                        result["bounds"]["all_bases"],
                    )
                ],
                result["example"]["verified_native"],
                flush=True,
            )
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    publish(args.output, audit(args.root))
