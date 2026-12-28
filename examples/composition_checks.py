"""Arithmetic checks shared by the independent composition study audits."""

import csv

import numpy as np


def identical(left, right, what):
    if left != right:
        raise ValueError(f"mismatch in {what}")


def close(a, b, what="reported values", *, tol=2e-12):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"invalid {what}")
    if not np.allclose(a, b, rtol=tol, atol=tol):
        raise ValueError(f"mismatch in {what}, max gap {abs(a - b).max()}")


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def recount(question, report, seeds, plan, arms, strata=None):
    """Use integer multiplicities until the final normalization, including crossed levels."""
    u, v = [np.asarray(arms[name], dtype=float) for name in (report["first"], report["second"])]
    difference = u - v
    identical(list(difference.shape), report["shape"], "group shape")
    identical(len(u), len(seeds), "seed count")
    close([u.mean(), v.mean()], [report["first_mean"], report["second_mean"]], question)
    totals = difference.reshape(len(seeds), -1).sum(axis=1)
    means = totals / (difference.size // len(seeds))
    close(means, [report["seed_differences"][str(i)] for i in seeds], question)
    close([means.mean(), means.std(ddof=1)], [report["mean"], report["sd"]], question)
    higher = report["direction"] == "higher"
    identical(
        report["supported"], bool(means.mean() > 0 if higher else means.mean() < 0), question
    )
    rng = np.random.default_rng(plan["seed"])

    def mult(n):
        return rng.multinomial(n, [1 / n] * n, size=plan["draws"])

    # First sum across sampled seeds. Use the same drawn groups for every sampled seed.
    pooled = np.tensordot(mult(len(seeds)), difference, axes=1)
    if difference.ndim == 3:
        a, n = mult(difference.shape[1]), mult(difference.shape[2])
        values = ((pooled * n[:, None, :]).sum(2) * a).sum(1)
    else:
        identical(len(strata), difference.shape[1], question)
        counts = np.empty_like(pooled)
        for key in dict.fromkeys(strata):
            mask = [s == key for s in strata]
            counts[:, mask] = mult(sum(mask))
        values = (pooled * counts).sum(axis=1)
    ci = np.percentile(values / difference.size, [2.5, 97.5])
    close(ci, report["interval"], f"{question} interval")
