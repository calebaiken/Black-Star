"""Fully synthetic digitized charge traces in pC. Timestamps and lifetimes in ns."""

import math

import numpy as np

from .lifetime import errors


def relative_time(onset, cfg):
    rise, decay = cfg["rise_ns"], cfg["decay_ns"]
    if not 0 < rise < decay or cfg["bin_ns"] <= 0 or cfg["duration_ns"] % cfg["bin_ns"]:
        raise ValueError("invalid pulse or digitizer")
    edges = np.arange(0, cfg["duration_ns"] + cfg["bin_ns"], cfg["bin_ns"])
    return np.maximum(edges[None, :] - np.asarray(onset)[:, None], 0), rise, decay


def generate(onset, cfg):
    """Analytic bin fractions for each pulse. Account for the unobserved right tail."""
    t, rise, decay = relative_time(onset, cfg)
    cumulative = (rise * np.expm1(-t / rise) - decay * np.expm1(-t / decay)) / (decay - rise)
    return np.diff(cumulative, axis=1)


def templates(onset, cfg):
    """Quadrature on each bin intersected with the causal part of a unit-area pulse."""
    t, rise, decay = relative_time(onset, cfg)
    points, weights = np.polynomial.legendre.leggauss(10)
    radius = np.diff(t, axis=1) / 2
    s = t[:, :-1, None] + radius[..., None] * (points + 1)
    current = (np.exp(-s / decay) - np.exp(-s / rise)) / (decay - rise)
    return radius * (current @ weights)


def reconstruct(traces, bank, grid):
    """Return fitted onset, charge, pedestal and sum of squared residuals per event."""
    data = traces - traces.mean(1, keepdims=True)
    centered = bank - bank.mean(1, keepdims=True)
    norm = (centered**2).sum(1)
    if (norm <= 0).any():
        raise ValueError("unidentifiable charge")
    scores = np.maximum(data @ centered.T, 0)
    idx = np.argmax(scores**2 / norm, axis=1)
    q = scores[np.arange(len(data)), idx] / norm[idx]
    pedestal = traces.mean(1) - q * bank[idx].mean(1)
    residual = traces - pedestal[:, None] - q[:, None] * bank[idx]
    return grid[idx], q, pedestal, (residual**2).sum(1)


def oracle_charge(traces, bank):
    """Least squares with the *true* onset supplied, one template per observation."""
    centered = bank - bank.mean(1, keepdims=True)
    return np.maximum((traces * centered).sum(1) / (centered**2).sum(1), 0)


def study(cfg):
    rng = np.random.default_rng(cfg["seed"])
    width = cfg["bin_ns"]
    lo, hi = cfg["onset_ns"]
    grid = np.arange(lo, hi + 1, width)
    bank = templates(grid, cfg)

    def events(count):
        return (
            rng.choice(grid, count),
            rng.uniform(*cfg["charge_pC"], count),
            rng.uniform(*cfg["pedestal_pC"], count),
            rng.normal(0, cfg["noise_pC"], (count, bank.shape[1])),
        )

    def observe(t, charge, offset, noise):
        return offset[:, None] + noise + charge[:, None] * generate(t, cfg)

    calibration = observe(*events(cfg["calibrate"]))
    scores = reconstruct(calibration, bank, grid)[-1]
    rank = math.ceil(0.99 * (len(scores) + 1))
    if rank > len(scores):
        raise ValueError("insufficient calibration traces")
    threshold = np.sort(scores)[rank - 1]
    onset, q, pedestal, noise = events(cfg["test"])
    shifted = onset + rng.uniform(-width / 2, width / 2, len(q))
    results = {"threshold_pC2": float(threshold), "rank": rank}
    for name, times in (("clean", onset), ("off_grid", shifted), ("pileup", onset)):
        traces = observe(times, q, pedestal, noise)
        if name == "pileup":
            second = generate(times + cfg["pileup_delay_ns"], cfg)
            traces += cfg["pileup_fraction"] * q[:, None] * second
        time_hat, q_hat, base_hat, sse = reconstruct(traces, bank, grid)
        true_bank = templates(times, cfg)
        results[name] = {
            "timing_ns": errors(time_hat - times),
            "charge_pC": errors(q_hat - q),
            "known_onset_charge_pC": errors(oracle_charge(traces, true_bank) - q),
            "pedestal_pC": errors(base_hat - pedestal),
            "max_template_error": float(abs(true_bank - generate(times, cfg)).max()),
            "flags": int((sse > threshold).sum()),
            "flag_rate": float((sse > threshold).mean()),
        }
    return results
