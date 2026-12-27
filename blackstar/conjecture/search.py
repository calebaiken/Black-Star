"""Inference consumes observations, training-only reference constructions and public grammar."""

from dataclasses import dataclass
from itertools import islice
from math import exp, log1p
from random import Random
from time import perf_counter

import numpy as np
import torch

from .domains import grammar
from .ir import BASIS, LIMIT, Candidate
from .model import DEFAULT_WEIGHTS, allowed, construct, numeric_features, term, tokens


@dataclass(frozen=True)
class Proposal:
    candidate: Candidate
    score: float
    confidence: float | None
    components: tuple


def derivative_matrix(rows):
    return np.array(
        [
            [
                u * (i * x ** (i - 1) * y**j if i else 0)
                + v * (j * x**i * y ** (j - 1) if j else 0)
                for i, j in BASIS
            ]
            for x, y, u, v in rows
        ],
        dtype=np.float64,
    )


def algebraic(obs):
    """Recover finite Euler exponents by triangularity, or solve for a sparse kernel vector."""
    if obs.domain == "A":
        v = [row[0] for row in obs.rows]
        if v[0] != 1:
            return []
        terms = []
        for k in range(1, min(13, len(v))):
            coeff = v[k]
            if not coeff:
                continue
            if abs(coeff) != 1 or len(terms) == 3:
                return []
            terms.append(k * coeff)
            if coeff == 1:
                for n in range(len(v) - 1, k - 1, -1):
                    v[n] -= v[n - k]
            else:
                for n in range(k, len(v)):
                    v[n] += v[n - k]
        if not terms or terms[0] < 0:
            return []
        return [Candidate("A", tuple(terms))]
    # Reduced row echelon form yields one vector per free variable. No hidden support.
    a = derivative_matrix(obs.rows)
    row = 0
    pivots = []
    for col in range(a.shape[1]):
        if row == len(a):
            break
        best = row + int(np.argmax(np.abs(a[row:, col])))
        if abs(a[best, col]) < 1e-7:
            continue
        a[[row, best]] = a[[best, row]]
        a[row] /= a[row, col]
        pivot = a[row].copy()
        a -= a[:, col, None] * pivot
        a[row] = pivot
        pivots.append(col)
        row += 1
    out = []
    for free in sorted(set(range(len(BASIS))) - set(pivots)):
        vector = np.zeros(len(BASIS))
        vector[free] = 1
        vector[pivots] = -a[:row, free]
        indices = np.flatnonzero(abs(vector) > 1e-7)
        values = vector[indices] / vector[indices[0]]
        if len(indices) <= 3 and np.allclose(np.abs(values), 1):
            out.append(
                Candidate(
                    "B",
                    tuple(int(i + 1) * (1 if v > 0 else -1) for i, v in zip(indices, values)),
                )
            )
    return out


def consistency(obs, c):
    if obs.domain == "A":
        # Truncate candidate factors using only the inference prefix.
        values = np.zeros(len(obs.rows), dtype=np.int64)
        values[0] = 1
        for k in c.terms:
            if abs(k) >= len(values):
                continue
            if k < 0:
                values[-k:] -= values[: len(values) + k].copy()
            else:
                for n in range(k, len(values)):
                    values[n] += values[n - k]
        return -log1p(float(np.mean(abs(values - np.array(obs.rows)[:, 0]))))
    matrix = derivative_matrix(obs.rows)
    r = sum((1 if t > 0 else -1) * matrix[:, abs(t) - 1] for t in c.terms)
    return -log1p(float(np.mean(abs(r))))


def utility(c):
    """Cheap structural preference: distinct scales for A, coverage of axes for B."""
    if c.domain == "A":
        return (max(map(abs, c.terms)) - min(map(abs, c.terms))) / LIMIT["A"]
    return sum(any(BASIS[abs(t) - 1][axis] for t in c.terms) for axis in (0, 1)) / 2


def features(c, lp, archive):
    # AXIOM binary tree size, including exponent literals, product and sum nodes.
    cost = len(c.terms)
    if c.domain == "B":
        cost = len(c.terms) - 1
        for t in c.terms:
            i, j = BASIS[abs(t) - 1]
            cost += int(i > 0 and j > 0) + sum(3 if e > 1 else 1 for e in (i, j) if e)
    atoms = set(c.terms)
    novelty = min(
        (len(atoms.symmetric_difference(record)) for record in archive), default=len(atoms)
    )
    return (lp, -cost, 0.0, utility(c), novelty)


def weighted(parts, w):
    return sum(v * k for v, k in zip(parts, (w.alpha, w.beta, w.gamma, w.delta, w.epsilon)))


def random_constructions(obs, rng, limit):
    found = {}
    for _ in range(limit * 30):
        p = ()
        while True:
            a = rng.choice(allowed(p, obs.domain))
            if a == 0:
                break
            p += (term(a),)
        found[Candidate(obs.domain, p)] = None
        if len(found) == limit:
            break
    return list(found)


@torch.inference_mode()
def proposals(
    obs,
    method,
    mode,
    seed,
    model,
    archive,
    limit=8,
    w=DEFAULT_WEIGHTS,
    sample=False,
    deadline=float("inf"),
):
    """Return at most limit candidates. Any observation consistency calls share this budget."""
    if mode not in ("rank", "construct") or not 1 <= limit <= 32:
        raise ValueError("invalid mode or budget")
    rng = Random(seed)
    pool = list(grammar(obs.domain)) if mode == "rank" else None
    work = {
        "pool": len(pool) if pool is not None else 0,
        "expanded": 0,
        "neural_scored": 0,
        "screened": 0,
    }
    if method in ("uniform", "complexity", "algebraic"):
        if method == "algebraic":
            candidates = algebraic(obs)
            if pool is not None:
                candidates = [c for c in candidates if c in pool]
        elif method == "complexity":
            candidates = list(islice(pool if pool is not None else grammar(obs.domain), limit))
        elif pool is None:
            candidates = random_constructions(obs, rng, limit)
        else:
            candidates = rng.sample(pool, limit)
        return [Proposal(c, 0.0, None, ()) for c in candidates[:limit]], work
    z = model.observation(numeric_features(obs.rows)[None])
    candidates = pool
    if mode == "construct":
        candidates, work["expanded"] = construct(model, z, width=8, sample=sample, seed=seed)
    ranks = []
    for i in range(0, len(candidates), 128):
        if perf_counter() >= deadline:
            work["neural_scored"] = len(ranks)
            return [], work
        batch = candidates[i : i + 128]
        scores = model.score(z.expand(len(batch), -1), tokens(batch), method).tolist()
        for c, lp in zip(batch, scores):
            f = features(c, lp, archive)
            ranks.append(Proposal(c, weighted(f, w), exp(min(0.0, lp)), f))
    work["neural_scored"] = len(ranks)
    ranks.sort(key=lambda p: p.score, reverse=True)
    shortlist = ranks[:limit]
    if w.gamma:
        measured = []
        for p in shortlist:
            lp, cost, _, u, n = p.components
            f = (lp, cost, consistency(obs, p.candidate), u, n)
            measured.append(Proposal(p.candidate, weighted(f, w), p.confidence, f))
        work["screened"] = len(shortlist)
        return sorted(measured, key=lambda p: p.score, reverse=True), work
    return shortlist, work
