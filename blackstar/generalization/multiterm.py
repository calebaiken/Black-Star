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

X = sp.Symbol("x")


def _coeff_exponent(term):
    c, n = term.as_coeff_exponent(X)
    if not c.is_Rational or not n.is_Rational:
        return None
    return Q(int(n.p), int(n.q)), Q(int(c.p), int(c.q))


def emit_derivative(expr) -> str:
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


class MultitermStudy:
    """Fit-compatible task: tokenized causal next-token on multi-term derivatives.

    When ``derive`` is True the target appends per-term arithmetic steps
    (``c*n=n-1``) after the answer, giving the model explicit supervision for
    the product and decrement it must recover.
    """

    def __init__(self, train, validation, shape, derive=False):
        self.train = train
        self.validation = validation
        self.derive = derive
        self.x, self.y = self._tensors(train)
        self.valid_x, self.valid_y = self._tensors(validation)
        self.probe = train[:8]
        self.metadata = {
            "task": "multiterm",
            "shape": shape,
            "train": len(train),
            "validation": len(validation),
            "derive": derive,
        }

    def _tensors(self, problems):
        xs, ys = [], []
        for p in problems:
            prefix = prompt_ids(p.prompt)
            tail = [T.encode(p.answer)]
            if self.derive:
                tail.append(T.encode("|" + ";".join(p.steps)))
            tail.append([T.EOS])
            target = [token for part in tail for token in part]
            if len(prefix) + len(target) - 1 > 96:
                continue  # skip examples that exceed context
            xs.append(torch.tensor((prefix + target)[:-1]))
            ys.append(torch.tensor([-100] * (len(prefix) - 1) + target))
        if not xs:
            raise ValueError("no examples fit the context window")
        pad = nn.utils.rnn.pad_sequence
        return pad(xs, batch_first=True, padding_value=T.PAD), pad(
            ys, batch_first=True, padding_value=-100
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
        answers = predict(model, [p.prompt for p in self.validation])
        ok = [int(a == p.answer) for a, p in zip(answers, self.validation)]
        result["exact"] = sum(ok) / max(1, len(ok))
        probe_answers = predict(model, [p.prompt for p in self.probe])
        probe_ok = [int(a == p.answer) for a, p in zip(probe_answers, self.probe)]
        result["probe_exact"] = sum(probe_ok) / max(1, len(probe_ok))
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

    answers = predict(
        model,
        [p.prompt for p in test_rows],
        limit=60 if derive else 25,
    )
    # Strip any derivation suffix after "|" before scoring the answer.
    clean_answers = [a.split("|", 1)[0] if a else None for a in answers]
    exact = sum(int(a == p.answer) for a, p in zip(clean_answers, test_rows)) / max(
        1, len(test_rows)
    )
    verified = 0
    from ..generalization.grading import coefficients

    for a, p in zip(clean_answers, test_rows):
        if a is None:
            continue
        try:
            if coefficients(a, "x", "real") == coefficients(p.answer, "x", "real"):
                verified += 1
        except ValueError:
            pass
    report = {
        "seed": seed,
        "derive": derive,
        "n_train": len(train_rows),
        "n_validation": len(val_rows),
        "n_test": len(test_rows),
        "steps": steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_exact": exact,
        "test_verified": verified / max(1, len(test_rows)),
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


class CurriculumMultitermStudy:
    """Curriculum task: sample problems by difficulty stage.

    Stages:
      1 -- level 1 only (simple monomials / low-degree polynomials)
      2 -- levels 1-2 (add multi-term polynomials, products)
      3 -- all levels including complex (compositions, nested, tree)

    Advances to the next stage when validation loss stops improving for
    ``patience`` validations, or when ``min_steps`` at the current stage
    have elapsed.  Exposes per-level validation metrics so progress can be
    tracked.
    """

    def __init__(self, train, validation, shape, derive=False):
        self.train = train
        self.validation = validation
        self.derive = derive
        self.shape = shape
        self.stage = 1
        self.max_stage = 3
        # Build full train tensors, tracking which level each position belongs to.
        xs, ys, levels = [], [], []
        for p in train:
            prefix = prompt_ids(p.prompt)
            tail = [T.encode(p.answer)]
            if self.derive:
                tail.append(T.encode("|" + ";".join(p.steps)))
            tail.append([T.EOS])
            target = [token for part in tail for token in part]
            if len(prefix) + len(target) - 1 > 96:
                continue
            xs.append(torch.tensor((prefix + target)[:-1]))
            ys.append(torch.tensor([-100] * (len(prefix) - 1) + target))
            levels.append(p.level)
        if not xs:
            raise ValueError("no examples fit the context window")
        pad = nn.utils.rnn.pad_sequence
        self.x = pad(xs, batch_first=True, padding_value=T.PAD)
        self.y = pad(ys, batch_first=True, padding_value=-100)
        # Map level -> indices into self.x/self.y.
        self.level_indices = {1: [], 2: [], 3: []}
        for pos, lvl in enumerate(levels):
            self.level_indices[lvl].append(pos)
        # Build tensors for each level's validation subset (for per-level metrics).
        val_by_level = {1: [], 2: [], 3: []}
        for p in validation:
            val_by_level[p.level].append(p)
        self.val_tensors = {}
        for lvl in (1, 2, 3):
            if val_by_level[lvl]:
                _, ty = self._tensors(val_by_level[lvl])
                self.val_tensors[lvl] = ty
            else:
                self.val_tensors[lvl] = None
        self.valid_x, self.valid_y = self._tensors(validation)
        self.probe = train[:8]
        self.metadata = {
            "task": "multiterm_curriculum",
            "shape": shape,
            "train": len(train),
            "validation": len(validation),
            "derive": derive,
        }

    def _stage_levels(self):
        if self.stage == 1:
            return (1,)
        if self.stage == 2:
            return (1, 2)
        return (1, 2, 3)

    def _tensors(self, problems):
        xs, ys = [], []
        for p in problems:
            prefix = prompt_ids(p.prompt)
            tail = [T.encode(p.answer)]
            if self.derive:
                tail.append(T.encode("|" + ";".join(p.steps)))
            tail.append([T.EOS])
            target = [token for part in tail for token in part]
            if len(prefix) + len(target) - 1 > 96:
                continue
            xs.append(torch.tensor((prefix + target)[:-1]))
            ys.append(torch.tensor([-100] * (len(prefix) - 1) + target))
        if not xs:
            raise ValueError("no examples fit the context window")
        pad = nn.utils.rnn.pad_sequence
        return pad(xs, batch_first=True, padding_value=T.PAD), pad(
            ys, batch_first=True, padding_value=-100
        )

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

    def loss(self, model, indices):
        x, y = self.x[indices], self.y[indices]
        return losses(model, (x, y)).mean(), int((y != -100).sum())

    def validate(self, model):
        val_loss = losses(model, (self.valid_x, self.valid_y))
        result = {"loss": val_loss.mean().item(), "stage": self.stage}
        # Per-level validation exact rates.
        for lvl in (1, 2, 3):
            ty = self.val_tensors[lvl]
            if ty is None:
                continue
            lvl_rows = [p for p in self.validation if p.level == lvl]
            answers = predict(model, [p.prompt for p in lvl_rows])
            ok = [int(a == p.answer) for a, p in zip(answers, lvl_rows)]
            result[f"level_{lvl}_exact"] = sum(ok) / max(1, len(ok))
        # Overall validation exact.
        answers = predict(model, [p.prompt for p in self.validation])
        ok = [int(a == p.answer) for a, p in zip(answers, self.validation)]
        result["exact"] = sum(ok) / max(1, len(ok))
        return result

    def advance(self):
        """Move to the next curriculum stage if not already at the max."""
        if self.stage < self.max_stage:
            self.stage += 1
            return True
        return False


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
    """Train with curriculum: stage 1 -> stage 2 -> stage 3.

    Returns the final report dict (test metrics on the held-out test set).
    """
    from pathlib import Path

    outdir = Path(outdir)
    train_rows, val_rows, test_rows = generate(seed, train, validation, test)
    study = CurriculumMultitermStudy(
        train_rows,
        val_rows,
        {"width": width, "heads": heads, "layers": layers, "context": context},
        derive=derive,
    )

    def factory():
        return TokenTransformer(
            T.vocab_size, width=width, heads=heads, layers=layers, context=context
        )

    best_overall = {"loss": float("inf"), "step": 0}
    total_steps = 0
    for stage in range(1, study.max_stage + 1):
        study.stage = stage
        print(f"[curriculum] stage {stage}: levels {study._stage_levels()}", flush=True)
        cfg = Settings(
            seed=seed,
            steps=steps_per_stage,
            batch=batch,
            lr=lr,
            validate_every=max(1, steps_per_stage // 10),
            precision="float32",
        )
        stage_dir = outdir / f"stage_{stage}"
        log = fit(factory, study, cfg, stage_dir)
        total_steps += log["step"]
        # Track best validation across stages.
        stage_best_loss = log["best_loss"]
        if stage_best_loss < best_overall["loss"]:
            best_overall["loss"] = stage_best_loss
            best_overall["step"] = total_steps
        print(
            f"[curriculum] stage {stage} done: step={log['step']} "
            f"best_loss={stage_best_loss:.4f} val_exact={log['history'][-1].get('validation', {}).get('exact', 0):.3f}",
            flush=True,
        )

    # Final evaluation on the held-out test set.
    model = factory().to(dtype=torch.float32)
    state = torch.load(outdir / "stage_3" / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    model.eval()

    answers = predict(model, [p.prompt for p in test_rows], limit=60 if derive else 25)
    clean_answers = [a.split("|", 1)[0] if a else None for a in answers]
    exact = sum(int(a == p.answer) for a, p in zip(clean_answers, test_rows)) / max(
        1, len(test_rows)
    )
    verified = 0
    from ..generalization.grading import coefficients

    for a, p in zip(clean_answers, test_rows):
        if a is None:
            continue
        try:
            if coefficients(a, "x", "real") == coefficients(p.answer, "x", "real"):
                verified += 1
        except ValueError:
            pass
    # Per-family test breakdown.
    from collections import Counter

    fam_total = Counter()
    fam_ok = Counter()
    for a, p in zip(clean_answers, test_rows):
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
        "n_train": len(train_rows),
        "n_validation": len(val_rows),
        "n_test": len(test_rows),
        "total_steps": total_steps,
        "parameters": sum(p.numel() for p in model.parameters()),
        "test_exact": exact,
        "test_verified": verified / max(1, len(test_rows)),
        "best_loss": best_overall["loss"],
        "family_breakdown": family_breakdown,
    }
    return report, model, test_rows
