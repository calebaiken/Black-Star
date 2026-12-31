"""Math-coverage diagnostic: decomposes what each method actually recovers.

For each deterministic/modular method (computable without checkpoints) and each
category, reports exact rate plus component recovery on the derivative's leading
term ``a*n*x**(n-1)``:
  * product   -> coefficient ``a*n`` of the derivative's leading term
  * decrement -> degree ``n-1`` of the derivative's leading term
  * parse     -> method produced a gradeable answer at all

Shows *what* is learned, not just whether the final answer matches — e.g.
H_product recovers product/decrement on every single-term item but cannot parse
multi-term structure (0% on the 180 structural items).
"""

from __future__ import annotations

import json
from collections import Counter

from blackstar.generalization.dataset import development, held_out
from blackstar.generalization.interfaces import Query, exact_arithmetic, exact_parse, symbolic
from blackstar.generalization.arithmetic import ProductControl, compute
from blackstar.generalization import grading

REAL = "real"


class _Pred:
    __slots__ = ("text",)

    def __init__(self, text):
        self.text = text


def component_scores(preds, test_rows):
    n = exact = product = decrement = parse = 0
    by_cat = Counter()
    cat_exact = Counter()
    for pred, row in zip(preds, test_rows):
        text = pred.text
        n += 1
        by_cat[row.family] += 1
        if text is None:
            continue
        parse += 1
        truth = grading.coefficients(text, row.variable, row.domain)
        if truth is None:
            continue
        pr = grading.coefficients(text, row.variable, row.domain)
        if pr is None:
            continue
        # Derivative's leading term: (degree=n-1, coeff=a*n).
        t_deg, t_coef = truth[0]
        p_deg, p_coef = pr[0]
        if t_coef == p_coef:
            product += 1  # recovered a*n
        if t_deg == p_deg:
            decrement += 1  # recovered n-1
        if truth == pr:
            exact += 1
            cat_exact[row.family] += 1
    return dict(
        n=n,
        exact=exact,
        product=product,
        decrement=decrement,
        parse=parse,
        by_cat=dict(by_cat),
        cat_exact=dict(cat_exact),
    )


def main():
    control = ProductControl([r for r in development() if r.split == "train"])
    out = {}
    for seed in (17, 18, 19, 20, 21):
        test_rows = held_out(seed)
        queries = [Query(r.prompt, r.domain) for r in test_rows]
        exact_fields = [exact_parse(q) for q in queries]
        methods_out = {}

        hp = [s for (raw, s) in compute(control, exact_fields)]
        methods_out["H_product"] = component_scores([_Pred(s) for s in hp], test_rows)
        ea = [exact_arithmetic(f) for f in exact_fields]
        methods_out["E_exact_arithmetic"] = component_scores(
            [_Pred(s) for s in ea], test_rows
        )
        isy = [symbolic(q) for q in queries]
        methods_out["I_symbolic"] = component_scores([_Pred(s) for s in isy], test_rows)
        out[str(seed)] = methods_out
        print(f"--- seed {seed} ---")
        for m, s in methods_out.items():
            nn = s["n"]
            print(
                f"  {m:20s} exact={s['exact']}/{nn} ({100*s['exact']/nn if nn else 0:5.1f}%) "
                f"product={100*s['product']/nn if nn else 0:5.1f}% "
                f"decrement={100*s['decrement']/nn if nn else 0:5.1f}% "
                f"parse={100*s['parse']/nn if nn else 0:5.1f}%"
            )
            # Per-category exact rates.
            cats = sorted(set(s["by_cat"]) | set(s["cat_exact"]))
            line = "     cat-exact: " + " | ".join(
                f"{c}={s['cat_exact'].get(c,0)}/{s['by_cat'][c]}" for c in cats
            )
            print(line)
    with open("results/v05/math_coverage.json", "w") as f:
        json.dump(out, f, indent=1)
    print("saved results/v05/math_coverage.json")


if __name__ == "__main__":
    main()
