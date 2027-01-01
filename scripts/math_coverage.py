"""Regrade standalone controls on power-transfer-1 against the dataset answers.

Counts use all queries. Leading components use only nonzero reference derivatives.
Missing, malformed and zero predictions recover neither component on that subset.
"""

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from blackstar.generalization import grading
from blackstar.generalization.arithmetic import ProductControl, compute
from blackstar.generalization.dataset import development, held_out
from blackstar.generalization.interfaces import (
    Query,
    differentiate_exact,
    differentiate_terms_exact,
    exact_arithmetic,
    exact_parse,
    symbolic,
)
from blackstar.geometry.records import publish


@dataclass(frozen=True)
class _Pred:
    text: str | None


def component_scores(preds, test_rows):
    counts = dict.fromkeys(
        (
            "n",
            "missing",
            "ungradeable",
            "wrong",
            "exact",
            "parse",
            "leading_n",
            "product",
            "decrement",
        ),
        0,
    )
    total, correct = Counter(), Counter()
    for pred, row in zip(preds, test_rows, strict=True):
        truth = grading.coefficients(row.answer, row.variable, row.domain)
        if truth is None:
            raise ValueError(f"ungradeable reference in {row.family}")
        counts["n"] += 1
        counts["leading_n"] += bool(truth)
        total[row.family] += 1
        if pred is None or pred.text is None:
            counts["missing"] += 1
            continue
        answer = grading.coefficients(pred.text, row.variable, row.domain)
        if answer is None:
            counts["ungradeable"] += 1
            continue
        counts["parse"] += 1
        if truth and answer:
            counts["product"] += truth[0][1] == answer[0][1]
            counts["decrement"] += truth[0][0] == answer[0][0]
        if answer == truth:
            counts["exact"] += 1
            correct[row.family] += 1
        else:
            counts["wrong"] += 1
    return {**counts, "by_cat": dict(total), "cat_exact": {k: correct[k] for k in total}}


def predictions(queries, control):
    fields = [exact_parse(q) for q in queries]
    return {
        "H_product": [s for _, s in compute(control, fields)],
        "exact_fields_arithmetic": [exact_arithmetic(f) for f in fields],
        "I_symbolic": [symbolic(q) for q in queries],
        "H_exact": [differentiate_exact(q) for q in queries],
        "H_terms": [differentiate_terms_exact(q) for q in queries],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/math_coverage.json"))
    path = parser.parse_args().output
    control = ProductControl([r for r in development() if r.split == "train"])
    out = {}
    for seed in range(17, 22):
        rows = held_out(seed)
        answers = predictions([Query(r.prompt, r.domain) for r in rows], control)
        scores = {
            name: component_scores(map(_Pred, values), rows) for name, values in answers.items()
        }
        out[str(seed)] = scores
        for name, r in scores.items():
            print(seed, name, r["exact"], "/", r["n"], "gradeable", r["parse"], flush=True)
    publish(path, out)


if __name__ == "__main__":
    main()
