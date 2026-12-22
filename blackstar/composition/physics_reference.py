"""Freeze and cross-check physical labels independently of the trainable fields."""

import math

import numpy as np
import torch

from ..geometry.reference import exact_clock, incidence, pack
from .design import STAGES
from .interactions import exact_force
from .physics_data import (
    audit,
    banks,
    blocks,
    clock_input,
    descriptors,
    encode_array,
    graph_input,
)


def _difference(a, b, limit):
    if a.shape != b.shape:
        raise ValueError("reference shapes differ")
    delta = float(np.max(np.abs(a - b)))
    if not math.isfinite(delta) or delta > limit:
        raise ArithmeticError(f"reference tolerance exceeded: {delta}")
    return delta


def _integrate(x, times, rhs, settings, analytic=None):
    """Batched independent IVPs on a common adaptive mesh. Count vectorized RHS calls."""
    from scipy.integrate import solve_ivp

    def solve(factor):
        result = solve_ivp(
            lambda t, y: rhs(y.reshape(x.shape)).ravel(),
            (0.0, times[-1]),
            x.ravel(),
            method="DOP853",
            t_eval=times,
            rtol=settings["rtol"] * factor,
            atol=settings["atol"] * factor,
        )
        if not result.success or result.t.size != len(times):
            raise ArithmeticError("reference integration failed")
        return result.y.T.reshape((len(times), *x.shape)).swapaxes(0, 1), result.nfev

    tight, calls = solve(1)
    loose, cheaper = solve(settings["looser_factor"])
    report = {
        "paths": len(x),
        "calls": calls,
        "loose_calls": cheaper,
        "tightening_max": _difference(tight, loose, settings["max"]),
    }
    if analytic is not None:
        report["analytic_max"] = _difference(tight, analytic, settings["max"])
        return analytic, report
    return tight, report


def clocks(rows, system, plan, stage, training):
    z, k = clock_input(rows, system)
    settings = plan["clock"]
    h = settings["dt"]
    length = plan["stages"][stage].get("horizon", settings["horizon"])
    harmonic = system != "duffing"
    if training:
        length = max(settings["targets"]) if harmonic else 2
    t = np.arange(length + 1, dtype=np.float64) * h
    x, w = z.numpy(), np.sqrt(k.numpy())
    radius = np.repeat([r["radius"] for r in rows], 4) / 10_000
    phase = np.repeat([r["phase"] for r in rows], 4) / 1_000_000 + np.tile(
        np.arange(4) / 4, len(rows)
    )
    q = radius * np.cos(2 * np.pi * phase)
    p = -radius * np.sin(2 * np.pi * phase)
    if harmonic:
        state = (x[:, :1] - 1j * x[:, 1:]) * np.exp(1j * w * t)
        analytic = np.stack((state.real, -state.imag), -1)

        def rhs(u):
            return w * np.column_stack((u[:, 1], -u[:, 0]))

    else:
        p *= np.sqrt(1 + (radius**2 + q**2) / 2)
        analytic = exact_clock("duffing", torch.zeros_like(k), z, h, length).numpy()

        def rhs(u):
            return np.column_stack((u[:, 1], -u[:, 0] - u[:, 0] ** 3))

    analytic[:, 0] = x
    reference, checks = _integrate(x, t, rhs, plan["reference"], analytic)
    checks["initial_max"] = _difference(x, np.stack((q, p), 1), 1e-12)
    if harmonic:
        complex_state = reference[:, :, 0] - 1j * reference[:, :, 1]
        speed = np.angle(complex_state[:, 1:] / complex_state[:, :-1]).mean(1) / h
        checks["rate_max"] = _difference(speed, w[:, 0], 1e-12)
    else:
        energy = (reference**2).sum(-1) / 2 + reference[:, :, 0] ** 4 / 4
        checks["energy_max"] = _difference(
            energy,
            np.broadcast_to(radius[:, None] ** 2 / 2 + radius[:, None] ** 4 / 4, energy.shape),
            1e-10,
        )
    if not training:
        return {"states": encode_array(reference)}, checks
    if harmonic:
        return {
            "states": encode_array(reference[:, settings["targets"]]),
            "energy": encode_array(w * radius[:, None] ** 2 / 2),
            "omega": encode_array(w),
        }, checks
    return {
        "states": encode_array(reference[:, 1:]),
        "force": encode_array(-x[:, :1] - x[:, :1] ** 3),
    }, checks


def network(rows, plan, stage, training):
    """One fixed incidence matrix per n, omitting all self interactions."""
    batch, alpha = graph_input(rows)
    q = batch.q.numpy()
    n = q.shape[1]
    if len({r["law"] for r in rows}) != 1:
        raise ValueError("mixed functional laws in a reference block")
    law = rows[0]["law"]
    i, j = np.triu_indices(n, 1)
    weights = batch.edges.numpy()[:, i, j, None]
    incidence_matrix = incidence(q)
    k = alpha.numpy()[:, :, None]
    mass = batch.mass.numpy()

    def force(x, mode):
        edges = incidence_matrix @ x
        s = (edges * edges).sum(-1, keepdims=True)
        g = np.exp(-k * (np.log1p(s) if mode == "algebraic" else s))
        return -incidence_matrix.T @ ((1 + 4 * g) * edges * weights / 5)

    initial = force(q, law)
    checks = {
        "force_max": _difference(
            initial, exact_force(batch.q, batch.edges, alpha, law).numpy(), 1e-12
        )
    }
    if training:
        return {"force": encode_array(initial)}, checks
    start = pack(batch.q, batch.p).numpy()
    settings = plan["network"]
    steps = plan["stages"][stage].get("horizon", settings["horizon"])
    t = np.arange(steps + 1, dtype=np.float64) * settings["dt"]

    def reference(mode):
        def rhs(state):
            a, p = state.reshape(len(rows), 2, n, 2).transpose(1, 0, 2, 3)
            return np.stack((p / mass, force(a, mode)), 1).reshape(start.shape)

        return _integrate(start, t, rhs, plan["reference"])

    path, record = reference(law)
    checks.update(record)
    targets = {"states": encode_array(path)}
    if law == "exponential":
        # One visible state and context, two possible hidden laws. Never two independent groups.
        other, record = reference("algebraic")
        targets["paired"] = encode_array(other)
        checks["paired"] = record
    return targets, checks


def design(plan):
    data = descriptors(plan)
    log = audit(data)
    log["references"] = {}
    records = {}
    for stage in STAGES:
        records[f"{stage}_banks"] = {
            str(i): banks(plan, stage, i) for i in plan["stages"][stage]["seeds"]
        }
        panels = {"test": {}, "development": {}}
        checks = log["references"][stage] = {}
        for system, parts in data[stage].items():
            checks[system] = {}
            for split, rows in parts.items():
                train = split in ("train", "validation")
                out = panels["development" if train else "test"].setdefault(system, {})
                if system == "graph":
                    labels, audit_rows = {}, {}
                    if split != "symmetry":
                        for count, _, section in blocks(rows):
                            labels[str(count)], audit_rows[str(count)] = network(
                                section, plan, stage, train
                            )
                else:
                    labels, audit_rows = clocks(rows, system, plan, stage, train)
                out[split] = {"inputs": rows, "targets": labels}
                checks[system][split] = audit_rows
        for part, catalogue in panels.items():
            records[f"{stage}_{part}"] = catalogue
    return records, log
