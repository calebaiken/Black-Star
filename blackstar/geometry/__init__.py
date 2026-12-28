"""Typed geometric operations and small structure-preserving experiments."""

from .actions import Euclidean, rotation
from .charts import Chart
from .tensors import Components, Jacobian, euclidean_metric, induced_metric
from .verification import verify_metric

__all__ = [
    "Chart",
    "Components",
    "Euclidean",
    "Jacobian",
    "euclidean_metric",
    "induced_metric",
    "rotation",
    "verify_metric",
]
