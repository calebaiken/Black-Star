"""Supplementary checks on frozen predictions. Never modify the primary grades."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import sympy as sp

from ..generalization.partition import sha, write
from .config import RECORDS, settings
from .data import development
from .evaluate import FIXED, ROUTES, catalogue, eligible, external, methods_and_seeds, recover
from .holdout import PUBLIC
from .metrics import grade
from .problems import canonical
from .report import compress
from .reproduce import inspect


def distributions(training):
    if not training or any(r.split != "train" for r in training):
        raise ValueError("priors must come from train only")
    priors = defaultdict(Counter)
    for r in training:
        priors[r.family][r.problem.target] += 1
    return dict(priors)


def pools(r):
    yield r.split
    if r.split in PUBLIC:
        yield "public"


def baselines(rows, priors):
    modes = {k: min(v, key=lambda t: (-v[t], t)) for k, v in priors.items()}
    counts = defaultdict(lambda: defaultdict(Counter))
    for r in rows:
        train = priors.get(r.family, {})
        target = r.problem.target
        for key in pools(r):
            counts[key][r.family].update(
                n=1,
                supported=int(bool(train)),
                seen=int(target in train),
                correct_mode=int(modes.get(r.family) == target),
                training_mass=train.get(target, 0),
            )
    for data in counts.values():
        for family, c in data.items():
            denominator = sum(priors.get(family, {}).values())
            c["expected_draw_accuracy"] = (
                c.pop("training_mass") / (denominator * c["n"]) if denominator else 0
            )
            c["mode_accuracy"] = c["correct_mode"] / c["n"]
    return dict(counts)


def crosscheck(r, p, g):
    """Independently compare accepted and rejected gradeable answers to the prompt."""
    if g.value is None:
        return "ungradable"
    try:
        value = canonical(p.text, r.problem.variable)
    except (ValueError, ArithmeticError, sp.PolynomialError):
        return "refused_" + g.outcome
    if (value == r.problem.target) != bool(g.ok):
        return "disagreed_" + g.outcome
    return "agreed_" + g.outcome


def audit_predictions(records, public, archive, blind, output):
    if Path(output).exists():
        raise FileExistsError(output)
    lock, evaluation = inspect(records)
    paths = {"public": Path(public), "blind": external(blind)}
    samples, inv = catalogue(archive, evaluation["blind_commitment"])
    if inv != evaluation["inventory"]:
        raise ValueError("different holdout inventory")
    priors = distributions([r for r in development() if r.split == "train"])
    checks = defaultdict(Counter)
    reuse = {}
    for name, seeds in methods_and_seeds(settings()).items():
        direct = name not in ROUTES and name not in FIXED
        for seed in seeds:
            totals = defaultdict(Counter)
            file = f"{name}-{seed}.jsonl"
            for kind, rows in samples.items():
                applicable = eligible(name, rows)
                digest = evaluation["predictions"][kind][file]
                answers = recover(paths[kind] / file, digest, applicable)
                for r, p in zip(applicable, answers, strict=True):
                    g = grade(r, p)
                    checks[kind][crosscheck(r, p, g)] += 1
                    if direct:
                        emitted = (
                            None
                            if g.value is None
                            else tuple((int(n), str(c)) for n, c in g.value)
                        )
                        train = priors.get(r.family, {})
                        observed = emitted in train
                        for split in pools(r):
                            totals[split + "/" + r.family].update(
                                n=1,
                                gradable=int(emitted is not None),
                                reused=int(observed),
                                reused_correct=int(observed and g.ok),
                                reused_when_novel=int(
                                    observed and r.problem.target not in train
                                ),
                            )
            if direct:
                reuse[f"{name}-{seed}"] = dict(totals)
    result = {
        "lock_sha256": sha(lock),
        "scores_sha256": evaluation["scores_sha256"],
        "second_parser": dict(checks),
        "given_family": baselines(samples["public"] + samples["blind"], priors),
        "direct_decoders": reuse,
    }
    if Path(output).suffix == ".gz":
        compress(Path(output), result)
    else:
        write(output, result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("public", type=Path)
    p.add_argument("blind", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--records", type=Path, default=RECORDS)
    args = p.parse_args()
    print(
        audit_predictions(args.records, args.public, args.archive, args.blind, args.output)[
            "second_parser"
        ]
    )
