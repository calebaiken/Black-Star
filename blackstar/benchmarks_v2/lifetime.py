"""Synthetic, gated exponential delays with accepted-sample uniform accidentals."""

from itertools import pairwise

import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import chi2


def bin_edges(cfg):
    lo, hi = cfg["gate_us"]
    width = cfg["bin_us"]
    if width <= 0 or not 0 <= lo < hi:
        raise ValueError("invalid timing gate")
    bins = round((hi - lo) / width)
    if bins < 2 or not np.isclose(bins * width, hi - lo, atol=1e-12, rtol=1e-12):
        raise ValueError("gate must contain a whole number of bins")
    return np.linspace(lo, hi, bins + 1)


def probabilities(edges, tau, background):
    """Conditional bin integrals, indexed by digitized time in microseconds."""
    if tau <= 0 or not 0 <= background < 1:
        raise ValueError("invalid exponential or background fraction")
    times = edges - edges[0]
    widths = np.diff(times)
    mass = np.exp(-times[:-1] / tau) * np.expm1(-widths / tau) / np.expm1(-times[-1] / tau)
    return (1 - background) * mass + background * widths / times[-1]


def quadrature(edges, tau, background):
    def decay(t):
        return np.exp(-t / tau) / tau

    lo, hi = edges[[0, -1]]
    norm = quad(decay, lo, hi)[0]

    def density(t):
        return (1 - background) * decay(t) / norm + background / (hi - lo)

    return np.array([quad(density, a, b)[0] for a, b in pairwise(edges)])


def acquire(rng, cfg, edges):
    """Sample individual accepted events by rejection. Return only binned measurements."""
    n = cfg["events"]
    tau = cfg["tau_us"]
    lo, hi = edges[[0, -1]]
    n_background = rng.binomial(n, cfg["background_fraction"])
    remaining = n - n_background
    events = [rng.uniform(lo, hi, n_background)]
    acceptance = np.exp(-lo / tau) * (-np.expm1(-(hi - lo) / tau))
    if acceptance < 0.01:
        raise ValueError("gate too narrow for rejection simulation")
    while remaining:
        batch = rng.exponential(tau, max(8, 2 * remaining))
        selected = batch[(batch >= lo) & (batch < hi)][:remaining]
        events.append(selected)
        remaining -= len(selected)
    return np.histogram(np.concatenate(events), edges)[0]


def fit(counts, edges, background, search, interval=True):
    """Conditional MLE and approximate 95% profile interval. Refuse truncated intervals."""

    def nll(tau):
        return -float(counts @ np.log(probabilities(edges, tau, background)))

    result = minimize_scalar(nll, method="bounded", bounds=search, options={"xatol": 1e-10})
    if not result.success:
        raise ArithmeticError("unresolved lifetime fit")
    tau = float(result.x)
    if not interval:
        return tau
    level = result.fun + chi2.ppf(0.95, 1) / 2

    def target(t):
        return nll(t) - level

    if min(target(search[0]), target(search[1])) <= 0:
        raise ArithmeticError("profile interval touches configured search boundary")
    return tau, brentq(target, search[0], tau), brentq(target, tau, search[1])


def errors(delta):
    return {
        "bias": float(np.mean(delta)),
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "sd": float(np.std(delta, ddof=1)),
    }


def study(cfg):
    rng = np.random.default_rng(cfg["seed"])
    edges = bin_edges(cfg)
    b = cfg["background_fraction"]
    tau = cfg["tau_us"]
    search = cfg["search_us"]
    p = probabilities(edges, tau, b)
    runs = []
    for _ in range(cfg["repeats"]):
        counts = acquire(rng, cfg, edges)
        estimate, low, high = fit(counts, edges, b, search)
        naive = np.average((edges[1:] + edges[:-1]) / 2, weights=counts)
        runs.append([estimate, low, high, fit(counts, edges, 0, search, False), float(naive)])
    observed, lower, upper, ignored, naive = np.array(runs).T
    coverage = np.mean((lower <= tau) & (tau <= upper))
    return {
        "max_probability_error": float(abs(p - quadrature(edges, tau, b)).max()),
        "normalization_error": float(abs(p.sum() - 1)),
        "mle_us": errors(observed - tau),
        "ignored_accidentals_us": errors(ignored - tau),
        "naive_us": errors(naive - tau),
        "coverage": float(coverage),
        "coverage_mc_se": float(np.sqrt(coverage * (1 - coverage) / len(runs))),
        "mean_width_us": float(np.mean(upper - lower)),
        "columns_us": ["mle", "low", "high", "ignored_accidentals", "naive"],
        "runs": runs,
    }
