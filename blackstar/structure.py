"""Exploratory baseline with a supplied monomial representation and integer prior."""

import sympy as sp
import torch

from .sentinel import ONE, parse


def coefficients(expr):
    tree = parse(expr, {"x": ONE, "y": ONE}).value
    if len(tree.free_symbols) != 1:
        raise ValueError("one variable required")
    variable = next(iter(tree.free_symbols))
    terms = [(int(c), n) for (n,), c in sp.Poly(tree, variable).terms() if n and c.is_Integer]
    if (
        len(terms) != 1
        or not sp.expand(tree - terms[0][0] * variable ** terms[0][1]).is_constant()
    ):
        raise ValueError("one integer monomial plus optional constant required")
    return terms[0]


def control(rows, interaction):
    def features(prompt):
        if not prompt.startswith("diff "):
            raise ValueError("unknown operation")
        a, n = coefficients(prompt[5:])
        return [1, a, n, a * n] if interaction else [1, a, n]

    train = [r for r in rows if r.split == "train"]
    x = torch.tensor([features(r.prompt) for r in train], dtype=torch.double)
    y = torch.tensor([coefficients(r.answer) for r in train], dtype=torch.double)
    weights = torch.linalg.lstsq(x, y, driver="gels").solution
    scores = {}
    for row in rows:
        score = scores.setdefault(row.split, {"count": 0, "correct": 0, "abstained": 0})
        score["count"] += 1
        try:
            vector = torch.tensor(features(row.prompt), dtype=torch.double)
            a, n = map(int, (vector @ weights).round().tolist())
            variable = "y" if "y" in row.prompt else "x"
            estimate = a * sp.Symbol(variable) ** n
            score["correct"] += int(estimate == parse(row.answer, {"x": ONE, "y": ONE}).value)
        except ValueError:
            score["abstained"] += 1
    return {"weights": weights.tolist(), "scores": scores}
