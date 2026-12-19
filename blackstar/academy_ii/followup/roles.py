"""Audit where each copied digit came from, including numerically invisible swaps."""

import numpy as np

from ...generalization.interfaces import OTHER, VARIABLE, A, B, Fields, N, read_fields
from ...generalization.manifest import file_sha
from ...nano import T, prompt_ids
from ..report import unpack


def reference(case):
    """Build reference token positions from independently reconstructed operands."""
    problem = case.item.problem
    a, n, b = map(str, problem.params)
    v = problem.variable
    power = [(VARIABLE, v), (OTHER, "**"), (N, n)]
    times = (OTHER, "*")
    plus = (OTHER, "+")
    if case.order in ("", "canonical"):
        parts = [(A, a), times, *power, plus, (B, b)]
    elif case.order == "commuted":
        parts = [*power, times, (A, a), plus, (B, b)]
    elif case.order in ("joint", "brackets"):
        if case.order == "brackets":
            power = [(OTHER, "("), *power, (OTHER, ")")]
        parts = [(B, b), plus, *power, times, (A, a)]
    else:
        raise ValueError("unknown role layout")
    parts.insert(0, (OTHER, "diff "))
    ids = [T.BOS, *(i for _, text in parts for i in T.encode(text)), T.SEP]
    tags = [OTHER, *(k for k, text in parts for _ in T.encode(text)), OTHER]
    if ids != prompt_ids(case.item.prompt) or read_fields(ids, tags) != Fields(
        *problem.params, v
    ):
        raise ValueError("role reconstruction failed")
    return ids, tags


def recover(directory, manifest, seed, names):
    key = f"tags-{seed}.json.gz"
    if file_sha(directory / key) != manifest[key]:
        raise ValueError("token predictions changed")
    saved = unpack(directory / key)
    if set(saved) != set(names):
        raise ValueError("incomplete reader panel")
    return saved


def confusion(reference, emitted, fields, cells):
    """Rows are true roles, columns predicted roles. Include the two control tokens."""
    matrices = []
    for (ids, truth), tags, copied in zip(reference, emitted, fields, strict=True):
        if (
            any(type(k) is not int or not 0 <= k < 5 for k in tags)
            or read_fields(ids, tags) != copied
        ):
            raise ValueError("copied operand disagrees with the token log")
        pairs = [5 * a + b for a, b in zip(truth, tags, strict=True)]
        matrices.append(np.bincount(pairs, minlength=25))
    x = np.asarray(matrices).reshape(-1, 5, 5)
    diagonal = x.diagonal(axis1=1, axis2=2)
    exact = (x.sum(1) == diagonal) & (x.sum(2) == diagonal)
    return {
        k: {
            "confusion": x[ii].sum(0).tolist(),
            "all_tags": int(exact[ii].all(1).sum()),
            "exact_spans": exact[ii].sum(0).tolist(),
        }
        for k, ii in cells.items()
    }
