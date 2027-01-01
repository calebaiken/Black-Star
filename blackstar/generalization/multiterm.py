"""Learned multi-term differentiation.

Trains a TokenTransformer decoder to differentiate multi-term power-series
expressions (polynomials, products, compositions, nested and tree forms) that
the single-term arithmetic methods (H_product, F_nmu, ...) cannot handle.

The dataset is generated symbolically with SymPy so every answer is exact, and
answers are emitted in the same canonical rational form used by the
generalization benchmark (``c*x**n + ...``) so they grade with
``grading.coefficients``.
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass
from fractions import Fraction as Q
from pathlib import Path

import sympy as sp
import torch
from torch import nn

from ..language import losses, predict
from ..nano import T, prompt_ids
from ..training import Settings, fit
from ..transformer import TokenTransformer
from .grading import coefficients

X = sp.Symbol("x")


def _coeff_exponent(term):
    c, n = term.as_coeff_exponent(X)
    if not c.is_Rational or not n.is_Rational:
        return None
    return Q(int(n.p), int(n.q)), Q(int(c.p), int(c.q))


def emit_derivative(expr) -> str | None:
    """Canonical rational rendering of a differentiated expression.

    Descending powers, explicit coefficients/exponents, ``+-`` collapsed to
    ``-``.  Empty / zero derivative renders as ``0``.
    """
    expanded = sp.expand(expr)
    if expanded == 0:
        return "0"
    terms = []
    for term in sp.Add.make_args(expanded):
        parsed = _coeff_exponent(term)
        if parsed is None:
            return None
        n, c = parsed
        if c == 0:
            continue
        terms.append((n, c))
    if not terms:
        return "0"
    parts = []
    for n, c in sorted(terms, reverse=True):
        if n == 0:
            parts.append(str(c))
        else:
            exponent = str(n) if n.denominator == 1 and n >= 0 else f"({n})"
            parts.append(f"{c}*x**{exponent}")
    return "+".join(parts).replace("+-", "-")


@dataclass(frozen=True)
class Problem:
    split: str
    family: str
    prompt: str
    answer: str
    steps: tuple[str, ...]
    level: int


def _derivation_steps(expr) -> tuple[str, ...]:
    """Per-term derivative arithmetic ``c*n=n-1`` for each nonzero power term."""
    expanded = sp.expand(expr)
    if expanded == 0:
        return ()
    steps = []
    for term in sp.Add.make_args(expanded):
        parsed = _coeff_exponent(term)
        if parsed is None:
            return ()
        n, c = parsed
        if c == 0:
            continue
        steps.append(f"{c}*{n}={c * n};{n}-1={n - 1}")
    return tuple(steps)


def _make(family, expr, split, level):
    answer = emit_derivative(sp.diff(expr, X))
    if answer is None:
        return None
    return Problem(split, family, f"diff {expr}", answer, _derivation_steps(expr), level)


def _series(level_rng, max_degree, max_terms, coeff_range):
    """Random polynomial with 1..max_terms terms."""
    n_terms = level_rng.randint(1, max_terms)
    powers = level_rng.sample(range(max_degree + 1), n_terms)
    terms = {p: Q(level_rng.randint(*coeff_range)) for p in powers}
    terms = {p: c for p, c in terms.items() if c != 0} or {0: Q(1)}
    return terms


def generate(seed=7, train=288, validation=72, test=144):
    """Generate train/validation/test multi-term derivative problems."""
    rng = random.Random(seed)
    rows = {"train": [], "validation": [], "test": []}

    # Polynomials: sum of a_i * x**n_i
    for i in range(train):
        terms = _series(rng, 6, 4, (-12, 12))
        expr = sum(c * X**n for n, c in terms.items())
        rows["train"].append(_make("polynomial", expr, "train", 2 + len(terms) // 3))
    for i in range(validation):
        terms = _series(rng, 6, 4, (-12, 12))
        expr = sum(c * X**n for n, c in terms.items())
        rows["validation"].append(_make("polynomial", expr, "validation", 2))
    for i in range(test):
        terms = _series(rng, 8, 6, (-20, 20))
        expr = sum(c * X**n for n, c in terms.items())
        rows["test"].append(_make("polynomial", expr, "test", 3))

    # Products: (poly1) * (poly2) + c
    for i in range(train // 2):
        p1 = _series(rng, 3, 3, (-6, 6))
        p2 = _series(rng, 3, 3, (-6, 6))
        c = Q(rng.randint(-9, 9))
        expr = sum(a * X**n for n, a in p1.items()) * sum(b * X**m for m, b in p2.items()) + c
        rows["train"].append(_make("product", expr, "train", 3))
    for i in range(test // 2):
        p1 = _series(rng, 4, 3, (-8, 8))
        p2 = _series(rng, 4, 3, (-8, 8))
        c = Q(rng.randint(-9, 9))
        expr = sum(a * X**n for n, a in p1.items()) * sum(b * X**m for m, b in p2.items()) + c
        rows["test"].append(_make("product", expr, "test", 3))

    # Compositions: a * (inner)**k + c
    for i in range(train // 2):
        inner = _series(rng, 3, 3, (-5, 5))
        k = rng.randint(2, 4)
        a = Q(rng.randint(-6, 6))
        c = Q(rng.randint(-9, 9))
        expr = a * (sum(coef * X**n for n, coef in inner.items()) ** k) + c
        rows["train"].append(_make("composition", expr, "train", 3))
    for i in range(test // 2):
        inner = _series(rng, 3, 3, (-5, 5))
        k = rng.randint(2, 4)
        a = Q(rng.randint(-6, 6))
        c = Q(rng.randint(-9, 9))
        expr = a * (sum(coef * X**n for n, coef in inner.items()) ** k) + c
        rows["test"].append(_make("composition", expr, "test", 3))

    # Nested: a * ((x+c)**2 + d)**2 + b
    for i in range(train // 4):
        c = Q(rng.randint(-5, 5))
        d = Q(rng.randint(-6, 6))
        a = Q(rng.randint(-6, 6))
        b = Q(rng.randint(-9, 9))
        expr = a * ((X + c) ** 2 + d) ** 2 + b
        rows["train"].append(_make("nested", expr, "train", 3))
    for i in range(test // 4):
        c = Q(rng.randint(-5, 5))
        d = Q(rng.randint(-6, 6))
        a = Q(rng.randint(-6, 6))
        b = Q(rng.randint(-9, 9))
        expr = a * ((X + c) ** 2 + d) ** 2 + b
        rows["test"].append(_make("nested", expr, "test", 3))

    # Tree: a * x**3 * (x+c)**2 + b
    for i in range(train // 4):
        c = Q(rng.randint(-5, 5))
        a = Q(rng.randint(-6, 6))
        b = Q(rng.randint(-9, 9))
        expr = a * X**3 * (X + c) ** 2 + b
        rows["train"].append(_make("tree", expr, "train", 3))
    for i in range(test // 4):
        c = Q(rng.randint(-5, 5))
        a = Q(rng.randint(-6, 6))
        b = Q(rng.randint(-9, 9))
        expr = a * X**3 * (X + c) ** 2 + b
        rows["test"].append(_make("tree", expr, "test", 3))

    for problems in rows.values():
        rng.shuffle(problems)
    return rows["train"][:train], rows["validation"][:validation], rows["test"][:test]


def _partition(train, validation, test):
    """Keep all test rows. Remove matching prompts from earlier splits only."""
    test_prompts = {p.prompt for p in test}
    held_out = test_prompts | {p.prompt for p in validation}
    filtered = [p for p in train if p.prompt not in held_out]
    dev = [p for p in validation if p.prompt not in test_prompts]
    if not filtered or not dev or not test:
        raise ValueError("empty partition after removing repeated prompts")
    return (
        filtered,
        dev,
        {
            "train": len(train) - len(filtered),
            "validation": len(validation) - len(dev),
        },
    )


def _predict(model, rows, derive):
    # Answer-only decoding requires EOS. Derivation decoding requires the
    # separator. An overlong prompt is a missing prediction in the denominator.
    context = len(model.decoder.position)
    indices = [i for i, p in enumerate(rows) if len(prompt_ids(p.prompt)) <= context]
    out = [None] * len(rows)
    values = predict(
        model, [rows[i].prompt for i in indices], limit=60 if derive else 25, derive=derive
    )
    for i, value in zip(indices, values, strict=True):
        out[i] = value
    return out


def _coefficients(text):
    """Long generated integer polynomials can exceed the frozen AST node cap.

    Only in this exploratory study, split flat integer sums into at most
    twelve separately graded terms. No grammar changes to power-transfer-1.
    """
    parsed = coefficients(text, "x", "real")
    if parsed is not None or not isinstance(text, str) or len(text) > 256:
        return parsed
    term = r"[0-9]+(?:\*x\*\*[0-9]+)?"
    if not re.fullmatch(rf"-?{term}(?:[+-]{term}){{1,11}}", text):
        return None
    result = {}
    for part in re.findall(rf"[+-]?{term}", text):
        piece = coefficients(part, "x", "real")
        if piece is None:
            return None
        for n, c in piece:
            result[n] = result.get(n, 0) + c
    return tuple(sorted(((n, c) for n, c in result.items() if c), reverse=True))


def _score(answers, rows):
    if not rows:
        raise ValueError("empty evaluation")
    exact = verified = 0
    for answer, row in zip(answers, rows, strict=True):
        truth = _coefficients(row.answer)
        if truth is None:
            raise ValueError("invalid derivative reference")
        exact += answer == row.answer
        verified += _coefficients(answer) == truth
    return exact / len(rows), verified / len(rows)


class MultitermStudy:
    """Fit a causal decoder and disclose any context-window exclusions."""

    def __init__(self, train, validation, shape, derive=False):
        self.derive = derive
        self.context = shape["context"]
        self.train, self.x, self.y = self._tensors(train)
        self.validation = validation
        val_fit, self.valid_x, self.valid_y = self._tensors(validation)
        self.probe = self.train[:8]
        self.metadata = {
            "task": "multiterm",
            "shape": shape,
            "derive": derive,
            "train": len(self.train),
            "validation": len(validation),
            "train_over_context": len(train) - len(self.train),
            "validation_loss_over_context": len(validation) - len(val_fit),
        }

    def _tensors(self, problems):
        rows, xs, ys = [], [], []
        for p in problems:
            prefix = prompt_ids(p.prompt)
            target = T.encode(p.answer)
            if self.derive:
                target += T.encode("|" + ";".join(p.steps))
            target += [T.EOS]
            if len(prefix) + len(target) - 1 > self.context:
                continue
            rows.append(p)
            xs.append(torch.tensor((prefix + target)[:-1]))
            ys.append(torch.tensor([-100] * (len(prefix) - 1) + target))
        if not rows:
            raise ValueError("no examples fit the context window")
        pad = nn.utils.rnn.pad_sequence
        return (
            rows,
            pad(xs, batch_first=True, padding_value=T.PAD),
            pad(ys, batch_first=True, padding_value=-100),
        )

    def sample(self, step, cfg, log):
        # Advance the global RNG (seeded once in fit.initialize) so each step
        # sees a fresh batch while the whole run stays reproducible.
        indices = torch.randperm(len(self.x))
        return indices[: cfg.batch].tolist()

    def loss(self, model, indices):
        x, y = self.x[indices], self.y[indices]
        return losses(model, (x, y)).mean(), int((y != -100).sum())

    def validate(self, model):
        val_loss = losses(model, (self.valid_x, self.valid_y))
        result = {"loss": val_loss.mean().item()}
        result["exact"], _ = _score(
            _predict(model, self.validation, self.derive), self.validation
        )
        result["probe_exact"], _ = _score(_predict(model, self.probe, self.derive), self.probe)
        return result


def train_and_evaluate(
    outdir,
    seed=7,
    train=288,
    validation=72,
    test=144,
    steps=400,
    batch=16,
    lr=1e-3,
    width=144,
    heads=4,
    layers=4,
    context=64,
    derive=False,
):
    """Train a TokenTransformer on multi-term derivatives and evaluate on test."""
    outdir = Path(outdir)
    train_rows, val_rows, test_rows = generate(seed, train, validation, test)
    train_rows, val_rows, removed = _partition(train_rows, val_rows, test_rows)
    study = MultitermStudy(
        train_rows,
        val_rows,
        {"width": width, "heads": heads, "layers": layers, "context": context},
        derive=derive,
    )

    def factory():
        return TokenTransformer(
            T.vocab_size, width=width, heads=heads, layers=layers, context=context
        )

    cfg = Settings(
        seed=seed, steps=steps, batch=batch, lr=lr, validate_every=50, precision="float32"
    )
    log = fit(factory, study, cfg, outdir)
    model = factory().to(dtype=torch.float32)
    state = torch.load(outdir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()

    answers = _predict(model, test_rows, derive)
    exact, verified = _score(answers, test_rows)
    report = {
        "seed": seed,
        "derive": derive,
        "n_train": len(study.train),
        "overlap_removed": removed,
        "train_over_context": study.metadata["train_over_context"],
        "validation_loss_over_context": study.metadata["validation_loss_over_context"],
        "n_validation": len(val_rows),
        "n_test": len(test_rows),
        "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_exact": exact,
        "test_verified": verified,
        "best_step": log["best_step"],
        "best_loss": log["best_loss"],
    }
    return report, model, test_rows


if __name__ == "__main__":
    import json
    import sys

    outdir = sys.argv[1] if len(sys.argv) > 1 else "runs/multiterm"
    report, _, _ = train_and_evaluate(outdir)
    print(json.dumps(report, indent=1))


# ---------------------------------------------------------------------------
# Curriculum learning: easy problems first, advance to harder ones
# ---------------------------------------------------------------------------


class CurriculumMultitermStudy(MultitermStudy):
    """Cumulative levels. The generator currently supplies levels 2 and 3."""

    def __init__(self, train, validation, shape, derive=False):
        super().__init__(train, validation, shape, derive)
        self.metadata["task"] = "multiterm_curriculum"
        self.level_indices = {}
        for i, p in enumerate(self.train):
            self.level_indices.setdefault(p.level, []).append(i)
        self.stages = sorted(self.level_indices)
        self.stage = self.stages[0]
        self.max_stage = self.stages[-1]

    def _stage_levels(self):
        return tuple(level for level in self.stages if level <= self.stage)

    def sample(self, step, cfg, log):
        levels = self._stage_levels()
        # Sample uniformly from the allowed levels, then uniformly within each.
        batch = []
        per_level = max(1, cfg.batch // len(levels))
        for lvl in levels:
            idx_pool = self.level_indices[lvl]
            if not idx_pool:
                continue
            chosen = torch.randperm(len(idx_pool))[:per_level].tolist()
            batch.extend(idx_pool[i] for i in chosen)
        # If we didn't fill the batch, top up from any allowed level.
        if len(batch) < cfg.batch:
            all_idx = [i for lvl in levels for i in self.level_indices[lvl]]
            remaining = cfg.batch - len(batch)
            extra = torch.randperm(len(all_idx))[:remaining].tolist()
            batch.extend(all_idx[i] for i in extra)
        return batch[: cfg.batch]

    def validate(self, model):
        result = super().validate(model)
        result["stage"] = self.stage
        for level in sorted({p.level for p in self.validation}):
            rows = [p for p in self.validation if p.level == level]
            result[f"level_{level}_exact"], _ = _score(_predict(model, rows, self.derive), rows)
        return result

    def advance(self):
        if self.stage == self.max_stage:
            return False
        self.stage = self.stages[self.stages.index(self.stage) + 1]
        return True


def train_curriculum(
    outdir,
    seed=7,
    train=500,
    validation=100,
    test=200,
    steps_per_stage=500,
    batch=32,
    lr=1e-3,
    width=288,
    heads=6,
    layers=6,
    context=96,
    derive=True,
    stage_patience=3,
):
    """Warm-start each populated stage from the preceding best checkpoint.

    Returns the final report dict (test metrics on the held-out test set).
    """
    from pathlib import Path

    outdir = Path(outdir)
    train_rows, val_rows, test_rows = generate(seed, train, validation, test)
    train_rows, val_rows, removed = _partition(train_rows, val_rows, test_rows)
    study = CurriculumMultitermStudy(
        train_rows,
        val_rows,
        {"width": width, "heads": heads, "layers": layers, "context": context},
        derive=derive,
    )

    previous = None

    def factory():
        model = TokenTransformer(
            T.vocab_size, width=width, heads=heads, layers=layers, context=context
        )
        if previous is not None:
            model.load_state_dict(previous)
        return model

    total_steps = 0
    for stage in study.stages:
        study.stage = stage
        study.metadata["stage"] = stage
        print(f"[curriculum] stage {stage}: levels {study._stage_levels()}", flush=True)
        cfg = Settings(
            seed=seed,
            steps=steps_per_stage,
            patience=stage_patience,
            batch=batch,
            lr=lr,
            validate_every=max(1, steps_per_stage // 10),
            precision="float32",
        )
        stage_dir = outdir / f"stage_{stage}"
        log = fit(factory, study, cfg, stage_dir)
        total_steps += log["step"]
        previous = torch.load(stage_dir / "best.pt", map_location="cpu", weights_only=True)[
            "model"
        ]
        stage_best_loss = log["best_loss"]
        print(
            f"[curriculum] stage {stage} done: step={log['step']} "
            f"best_loss={stage_best_loss:.4f} val_exact={log['history'][-1].get('validation', {}).get('exact', 0):.3f}",
            flush=True,
        )

    # Final evaluation on the held-out test set.
    model = factory().to(dtype=torch.float32)
    model.eval()
    clean_answers = _predict(model, test_rows, derive)
    exact, verified = _score(clean_answers, test_rows)
    # Per-family test breakdown.
    from collections import Counter

    fam_total = Counter()
    fam_ok = Counter()
    for a, p in zip(clean_answers, test_rows, strict=True):
        fam_total[p.family] += 1
        if a == p.answer:
            fam_ok[p.family] += 1
    family_breakdown = {
        fam: {"exact": fam_ok[fam] / max(1, fam_total[fam]), "n": fam_total[fam]}
        for fam in sorted(fam_total)
    }

    report = {
        "seed": seed,
        "derive": derive,
        "curriculum": True,
        "stages": study.stages,
        "n_train": len(study.train),
        "overlap_removed": removed,
        "train_over_context": study.metadata["train_over_context"],
        "validation_loss_over_context": study.metadata["validation_loss_over_context"],
        "n_validation": len(val_rows),
        "n_test": len(test_rows),
        "total_steps": total_steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_exact": exact,
        "test_verified": verified,
        "best_loss": log["best_loss"],
        "family_breakdown": family_breakdown,
    }
    return report, model, test_rows
