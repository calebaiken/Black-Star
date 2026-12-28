"""Score independent post-study probes and record scalar mechanisms explicitly."""

import argparse
import json
from pathlib import Path

import torch

from .arithmetic import compute, examples, features
from .followup import read_prompts, restore
from .grading import coefficients
from .inference import Prediction
from .interfaces import Query, exact_arithmetic, exact_parse, symbolic
from .manifest import file_sha
from .metrics import paired, score_row, stats
from .partition import public_rows
from .probes import FREEZE, configuration, freeze, probes
from .report import compact
from .train import digest_weights
from .train import restore as primary_restore


def numeric_scores(x, y):
    delta = (x - y).abs()
    correct = delta < 0.5
    return {
        "product_mae": delta[:, 0].mean().item(),
        "decrement_mae": delta[:, 1].mean().item(),
        "product_max": delta[:, 0].max().item(),
        "decrement_max": delta[:, 1].max().item(),
        "joint": correct.all(1).double().mean().item(),
    }


def valid(row, text):
    return coefficients(text, row.variable, row.domain) == coefficients(
        row.answer, row.variable, row.domain
    )


def parser_scores(rows, fields, arithmetic):
    count = len(rows)
    nums = {
        k: compute(m, fields) for k, m in arithmetic.items() if k in ("frozen", "both_signed")
    }
    sums = {}
    for i, (row, f) in enumerate(zip(rows, fields)):
        result, _ = score_row(row, Prediction(exact_arithmetic(f), f))
        values = {
            k: result[k]
            for k in [
                "coefficient",
                "degree",
                "offset",
                "variable",
                "parse",
                "readable",
                "verified",
                "equivalent",
            ]
        }
        for k, out in nums.items():
            values[k] = int(valid(row, out[i][1]))
        for k, v in values.items():
            sums[k] = sums.get(k, 0) + v
    return {k: v / count for k, v in sums.items()}


def load_models(root, seed, plan):
    fits = {}
    models = {}
    for method in plan["arithmetic"] + plan["readers"]:
        path = root / f"{method}-{seed}"
        fit = json.loads((path / "fit.json").read_text())
        model, log = restore(path / "last.pt")
        held = fit["checkpoints"]["last"]
        if (
            fit["meta"] != log["meta"]
            or log["step"] != fit["meta"]["settings"]["steps"]
            or held["weights_sha256"] != digest_weights(model)
            or held["file_sha256"] != file_sha(path / "last.pt")
        ):
            raise ValueError("modified fit")
        models[method] = model
        fits[method] = fit
    return models, fits


def summarize(records, baseline):
    summary = {}
    for method, runs in records.items():
        controls = records[baseline]
        for group in runs[0]:
            summary.setdefault(method, {})[group] = {}
            for metric in runs[0][group]:
                items = [r[group][metric] for r in runs]
                control = [r[group][metric] for r in controls]
                summary[method][group][metric] = {
                    **stats(items),
                    "difference": paired(items, control),
                }
    return summary


@torch.no_grad()
def analyze(primary, root):
    plan = configuration()
    if freeze() != json.loads(FREEZE.read_text()):
        raise ValueError("probe data changed")
    rows = probes(plan)
    if any(symbolic(Query(r.prompt, r.domain)) != r.answer for r in rows):
        raise ValueError("unexpected probe label")
    groups = {k: [r for r in rows if r.split == k] for k in sorted({r.split for r in rows})}
    training_x, training_y = examples([r for r in public_rows() if r.split == "train"])
    # Unconstrained linear control for the additive unit. The training design must have full rank.
    solution = torch.linalg.lstsq(training_x, training_y[:, 1], driver="gelsd")
    if int(solution.rank) != 4:
        raise ValueError("linear decrement unidentifiable")
    first = json.loads(Path("results/v05/training.json").read_text())["runs"]
    weights, manifest, readers, numbers = {}, {}, {}, {}
    for seed in plan["seeds"]:
        trained, fits = load_models(root, seed, plan)
        manifest[seed] = fits
        original, _ = primary_restore(primary / f"nmu-{seed}" / "last.pt")
        if (
            digest_weights(original)
            != first[f"nmu-{seed}"]["checkpoints"]["last"]["weights_sha256"]
        ):
            raise ValueError("primary weights changed")
        arithmetic = {"frozen": original, **{m: trained[m] for m in plan["arithmetic"]}}
        weights[seed] = {}
        for method, model in arithmetic.items():
            weights[seed][method] = {
                "multiply": model.multiply.tolist(),
                "add": model.add.flatten().tolist(),
            }
            scores = {}
            ls = {}
            for group, items in groups.items():
                exact = [exact_parse(Query(r.prompt, r.domain)) for r in items]
                x = torch.tensor([features(f) for f in exact], dtype=torch.float64)
                y = torch.stack([x[:, 0] * x[:, 1], x[:, 1] - 1], 1)
                outputs = model(x)
                scores[group] = numeric_scores(outputs, y)
                if method == "frozen":
                    ls[group] = numeric_scores(
                        torch.stack([outputs[:, 0], x @ solution.solution], 1), y
                    )
            numbers.setdefault(method, []).append(scores)
            if ls:
                numbers.setdefault("least_squares_decrement", []).append(ls)
        for method in plan["readers"]:
            scores = {}
            for group, items in groups.items():
                fields = read_prompts(trained[method], [r.prompt for r in items])
                scores[group] = parser_scores(items, fields, arithmetic)
            readers.setdefault(method, []).append(scores)
    return {
        "config": plan,
        "weights": weights,
        "training": manifest,
        "least_squares_add": solution.solution.tolist(),
        "numeric": summarize(numbers, "frozen"),
        "readers": summarize(readers, "causal"),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    compact(args.output, analyze(args.primary, args.root))


if __name__ == "__main__":
    main()
