"""Independent single-head NMU and NAU fits, and explicit linear controls."""

import math
from fractions import Fraction

import torch

from ..generalization.arithmetic import ArithmeticUnits, supplied_features

HEAD = {"multiply": 0, "decrement": 1}
CONDITIONS = {
    "multiply": ("aligned", "crossed", "factors", "degree"),
    "decrement": ("aligned", "crossed", "degree"),
}


def intervention(x, condition):
    """Align only the nuisance sign with n during training. Keep reference labels unchanged."""
    if condition == "aligned":
        x = x.clone()
        x[:, 2] = x[:, 2].abs() * x[:, 1].sign()
    return x


class SingleUnit(ArithmeticUnits):
    """Freeze the unused output. Omitted inputs are set to the operation's identity."""

    def __init__(self, operation, condition):
        if operation not in CONDITIONS or condition not in CONDITIONS[operation]:
            raise ValueError("unregistered operator intervention")
        super().__init__()
        self.operation = operation
        self.condition = condition
        self.multiply.requires_grad_(operation == "multiply")
        self.add.requires_grad_(operation == "decrement")
        self.columns = {
            "aligned": (0, 1, 2, 3),
            "crossed": (0, 1, 2, 3),
            "factors": (0, 1),
            "degree": (1, 3),
        }[condition]

    def forward(self, x):
        if x.ndim != 2 or x.shape[1] != 4:
            raise ValueError("expected [batch,4] primitive inputs")
        if len(self.columns) < 4:
            values = torch.full_like(x, int(self.operation == "multiply"))
            values[:, self.columns] = x[:, self.columns]
            x = values
        return super().forward(x)[:, HEAD[self.operation]]

    def penalty(self):
        w = self.multiply if self.operation == "multiply" else self.add.flatten().abs()
        w = w[list(self.columns)]
        return torch.minimum(w, 1 - w).mean()

    def coefficients(self):
        return (
            (self.multiply if self.operation == "multiply" else self.add.flatten())
            .detach()
            .tolist()
        )


def controls(rows):
    """Fit on training data only. Return rank and coefficients for the frozen lock."""
    x = torch.tensor([r["x"] for r in rows], dtype=torch.float64)
    y = torch.tensor([r["y"] for r in rows], dtype=torch.float64)
    models = {}
    for name, matrix in (("affine", x), ("supplied", supplied_features(x))):
        fit = torch.linalg.lstsq(matrix, y, driver="gelsd")
        if fit.rank != matrix.shape[1]:
            raise ArithmeticError("rank-deficient control")
        models[name] = {
            "rank": int(fit.rank),
            "coefficients": fit.solution.tolist(),
            "singular_values": fit.singular_values.tolist(),
        }
    return models


def margins(raw, target):
    """Round ties to even. The signed margin is to the target interval, even on mistakes."""
    if not math.isfinite(raw):
        raise ArithmeticError("nonfinite primitive")
    error = raw - target
    return {
        "error": error,
        "absolute": abs(error),
        "squared": error**2,
        "margin": 0.5 - abs(error),
        "half_distance": 0.5 - abs(raw - round(raw)),
        "rounded": int(round(raw) == target),
        "tie": int(abs(raw - round(raw)) == 0.5),
    }


def rational_forward(model, x):
    """Exact value of the fitted binary parameters, separate from FP32 execution."""
    weights = model.coefficients()
    active = [(Fraction(weights[i]), Fraction(x[i])) for i in model.columns]
    if model.operation == "multiply":
        return math.prod(1 + w * (v - 1) for w, v in active)
    return sum(w * v for w, v in active)
