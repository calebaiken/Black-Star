"""Additional checks on immutable direct logs and on the full integer operand ranges."""

import argparse
import math
from collections import Counter, defaultdict
from fractions import Fraction as Q
from pathlib import Path

import torch

from ...generalization.arithmetic import ArithmeticUnits
from ...generalization.manifest import file_sha
from ...generalization.partition import sha
from ..config import read
from ..data import development
from ..diagnostics import baselines, crosscheck, distributions
from ..evaluate import external, recover
from ..metrics import grade
from ..report import compress
from ..rounding import GAMMA, coefficients
from . import support
from .design import ROOT, decoders, settings
from .inference import cohorts, files
from .lock import load_lock
from .panels import load_panel


def verify_responses(rows, directory, digests, cfg):
    """Compare the rational grader to a restricted SymPy route and measure target reuse."""
    priors = distributions([r for r in development() if r.split == "train"])
    checks, reuse = defaultdict(Counter), {}
    for method in decoders(cfg):
        for seed in cfg["followup"]["seeds"]:
            key = f"{method}-{seed}"
            path = directory / (key + ".jsonl")
            predictions = recover(path, digests[path.name], rows)
            totals = defaultdict(Counter)
            for r, p in zip(rows, predictions, strict=True):
                g = grade(r, p)
                checks[r.split][crosscheck(r, p, g)] += 1
                observed = False
                if g.value is not None:
                    emitted = tuple((int(n), str(c)) for n, c in g.value)
                    observed = emitted in priors[r.family]
                totals[r.split + "/" + r.family].update(
                    n=1,
                    gradeable=int(g.value is not None),
                    reused=int(observed),
                    correct=g.ok,
                    correct_reused=int(g.ok and observed),
                )
            reuse[key] = dict(totals)
    baselines_by_split = baselines(rows, priors)
    return {
        "second_parser": dict(checks),
        "training_targets": reuse,
        "family_priors": {k: baselines_by_split[k] for k in checks},
    }


def boxes():
    """All suffixes, even those absent from both evaluation panels."""
    for start in (200, 2000):
        for n in range(4, 13):
            swap = n + 3 if n <= 6 else 4 + (n - 7) % 3
            for level, b in (("base", 3), ("swap", swap), ("wide", 314)):
                yield (
                    f"{len(str(start))}/{n}/{level}",
                    [(start + i, n, b, 1) for i in range(10, 90)],
                )


def enclose(w, x):
    """Bound the unrounded affine residual with the standard dot product gamma_7.

    The four integer inputs are exactly representable. The source weights have
    binary denominators at most 2**64. Neither subnormal arithmetic nor overflow
    can occur in these boxes. Decisions touching a half-unit boundary abstain.
    """
    terms = [v * t for v, t in zip(w, x, strict=True)]
    error = sum(terms) - (x[1] - 1)
    radius = GAMMA * sum(map(abs, terms))
    margin = Q(1, 2) - abs(error)
    kind = "correct" if margin > radius else "wrong" if margin < -radius else "unresolved"
    return error, radius, kind


@torch.inference_mode()
def exhaustive(weights):
    """Check both [1,4] and [4320,4] evaluation shapes against the rational bounds."""
    w = coefficients(weights)
    model = ArithmeticUnits()
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float32) for k, v in weights.items()})
    levels = dict(boxes())
    matrix = torch.tensor([x for rows in levels.values() for x in rows], dtype=torch.float32)
    batched = iter(model(matrix).tolist())
    certified_product = weights["multiply"][:3] == [1, 1, 0]
    totals = Counter()
    cells = {}
    for name, inputs in levels.items():
        counts = Counter(
            correct=0,
            wrong=0,
            unresolved=0,
            observed_correct=0,
            batch_changed_integer=0,
            rational_changed_integer=0,
            product_exact=0,
        )
        margins, radii = [], []
        for x in inputs:
            p, d = model(torch.tensor([x], dtype=torch.float32))[0].tolist()
            q, v = next(batched)
            error, radius, verdict = enclose(w, x)
            expected = x[1] - 1
            answer = x[0] * x[1]
            for value in (d, v):
                if abs(Q(value) - expected - error) > radius or (
                    verdict != "unresolved"
                    and (round(value) == expected) != (verdict == "correct")
                ):
                    raise ArithmeticError("binary32 output violated the decision enclosure")
            if certified_product and (p != answer or q != answer):
                raise ArithmeticError("integer multiplication identity failed")
            counts[verdict] += 1
            counts.update(
                observed_correct=int(round(d) == expected),
                batch_changed_integer=int(round(d) != round(v)),
                rational_changed_integer=int(round(d) != round(expected + error)),
                product_exact=int(p == answer and q == answer),
            )
            radii.append(radius)
            margins.append(Q(1, 2) - abs(error))
        totals.update(counts)
        cells[name] = {
            **counts,
            "worst_weight_margin": float(min(margins)),
            "best_weight_margin": float(max(margins)),
            "max_forward_bound": math.nextafter(float(max(radii)), math.inf),
        }
    return {
        "inputs": len(matrix),
        "product_identity": certified_product,
        "totals": dict(totals),
        "cells": cells,
    }


def run(records, root, output, commitments=ROOT):
    if output.exists():
        raise FileExistsError(output)
    root = external(root)
    cfg = settings()
    torch.set_num_threads(cfg["threads"])
    summary, fits = load_lock(records)
    result = {
        "study_sha256": sha(summary),
        "gamma7": str(GAMMA),
        "integer_boxes": {},
        "panels": {},
    }
    for panel in ("A", "B"):
        report = read(records / panel / "summary.json")
        saved = read(records / panel / "predictions.json")
        commitment = read(commitments / f"panel_{panel}.json")
        if (
            sha(saved) != report["prediction_sha256"]
            or report["study_sha256"] != sha(summary)
            or report["commitment_sha256"] != sha(commitment)
            or set(saved["files"]) != set(files(cfg))
            or report["scores_file_sha256"] != file_sha(records / panel / "scores.json.gz")
        ):
            raise ValueError("unmatched primary evidence")
        cases, _ = load_panel(root / panel, panel, commitment)
        direct, _ = cohorts(cases)
        data = verify_responses(direct, external(root / ("logs-" + panel)), saved["files"], cfg)
        data["effective_inputs"] = support.analyze(
            cases, external(root / ("logs-" + panel)), saved["files"], cfg
        )
        result["panels"][panel] = {"scores_sha256": report["scores_sha256"], **data}
    for name, entry in fits.items():
        if name.startswith("units_"):
            result["integer_boxes"][name] = exhaustive(entry["weights"])
    compress(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("records", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--commitments", type=Path, default=ROOT)
    print("Diagnostics", sha(run(**vars(p.parse_args()))))
