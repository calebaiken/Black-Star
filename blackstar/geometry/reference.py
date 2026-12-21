"""Independent controls for synthesized trajectories. SciPy is used only in the study."""

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ..guidance.mechanics import classical, energy
from ..guidance.reference import adaptive, tensor_hash
from .data import by_size, clock_labels, starts
from .dynamics import OSCILLATORS
from .particles import Particles, angular, kick_drift_kick, spring_energy, spring_force


@dataclass(frozen=True)
class Reference:
    path: Tensor
    checks: dict
    controls: dict[str, Tensor]


def exact_clock(system, time, start, h, steps):
    """Independent fundamental solutions, with Jacobi elliptic functions for closed nonlinear cases."""
    import numpy as np
    from scipy.special import ellipj, ellipkinc

    if system not in OSCILLATORS or h <= 0 or steps < 1:
        raise ValueError("unsupported clock or grid")
    q, v = (start[:, k : k + 1].double().numpy() for k in range(2))
    dt = np.arange(steps + 1, dtype=np.float64)[None, :] * h
    t0 = time.double().numpy()
    if system == "duffing":
        # A² = sqrt(1+4E)-1, written without subtraction near the origin.
        four_e = 2 * (q * q + v * v) + q**4
        a2 = four_e / (np.sqrt(1 + four_e) + 1)
        a, scale = np.sqrt(a2), np.sqrt(1 + a2)
        m = a2 / (2 * (1 + a2))
        phi = np.arctan2(-v / np.sqrt(1 + (a2 + q * q) / 2), q)
        u = ellipkinc(phi, m) + dt * scale
        sn, cn, dn, _ = ellipj(u, m)
        result = (a * cn, -a * scale * sn * dn)
    elif system == "pendulum":
        # sin(q/2) = k sn(t+u0 | k²), v = 2k cn(t+u0 | k²).
        m = np.sin(q / 2) ** 2 + (v / 2) ** 2
        if np.any(m >= 1) or np.any(np.abs(q) >= np.pi):
            raise ValueError("only the central libration chart is supported")
        u = ellipkinc(np.arctan2(np.sin(q / 2), v / 2), m) + dt
        sn, cn, _, _ = ellipj(u, m)
        result = (2 * np.arcsin(np.sqrt(m) * sn), 2 * np.sqrt(m) * cn)
    elif system == "damped":
        w = math.sqrt(0.99)
        c, s = np.cos(w * dt), np.sin(w * dt)
        envelope = np.exp(-dt / 10)
        result = (
            envelope * (q * c + (v + 0.1 * q) * s / w),
            envelope * (v * c - (q + 0.1 * v) * s / w),
        )
    else:
        if system == "driven":
            q, v = q + 0.1 * np.cos(2 * t0), v - 0.2 * np.sin(2 * t0)
        p = q * np.cos(dt) + v * np.sin(dt)
        speed = v * np.cos(dt) - q * np.sin(dt)
        if system == "driven":
            p -= 0.1 * np.cos(2 * (dt + t0))
            speed += 0.2 * np.sin(2 * (dt + t0))
        result = (p, speed)
    return torch.from_numpy(np.stack(result, axis=-1))


def incidence(q):
    """NumPy incidence matrix, one row per unordered edge instead of directed messages."""
    import numpy as np

    n = q.shape[-2]
    i, j = np.triu_indices(n, 1)
    basis = np.eye(n)
    return basis[i] - basis[j]


def reference_force(q):
    import numpy as np

    d = incidence(q)
    edges = d @ q
    coefficient = (4 + np.sum(edges**2, axis=-1, keepdims=True)) / 10
    return -d.T @ (coefficient * edges)


def pack(q: Tensor, p: Tensor):
    return torch.cat([q.flatten(-2), p.flatten(-2)], -1)


def unpack(state: Tensor):
    return state.reshape(*state.shape[:-1], 2, -1, 2).unbind(-3)


def spring_adaptive(batch: Particles, h, steps, rtol, atol):
    import numpy as np
    from scipy.integrate import solve_ivp

    if batch.source is not None or not torch.equal(
        batch.edges, 1 - torch.eye(batch.q.size(1), dtype=batch.q.dtype).expand_as(batch.edges)
    ):
        raise ValueError("reference requires an isolated unit complete graph")
    times = np.arange(steps + 1) * h
    d = incidence(batch.q)
    paths = []
    for start, mass in zip(pack(batch.q, batch.p).numpy(), batch.mass.numpy(), strict=True):

        def rhs(t, z, mass=mass):
            q, p = z.reshape(2, -1, 2)
            v = p / mass
            diff = d @ q
            f = -d.T @ (diff * ((4 + (diff * diff).sum(-1, keepdims=True)) / 10))
            return np.stack([v, f]).ravel()

        solution = solve_ivp(
            rhs, (0, times[-1]), start, method="DOP853", t_eval=times, atol=atol, rtol=rtol
        )
        if (
            not solution.success
            or solution.y.shape[1] != len(times)
            or not np.isfinite(solution.y).all()
        ):
            raise ArithmeticError("spring reference failed")
        paths.append(solution.y.T)
    return torch.from_numpy(np.stack(paths))


def particle_path(batch: Particles, force, h, steps, substeps=1):
    q, p = batch.q, batch.p
    path = [pack(q, p)]
    for _ in range(steps):
        for _ in range(substeps):
            q, p = kick_drift_kick(force, q, p, batch.mass, h / substeps)
        path.append(pack(q, p))
    return torch.stack(path, 1)


def clock_path(system, t, start, h, steps, method, substeps=1):
    path = [start]
    for i in range(steps):
        for j in range(substeps):
            start = classical(system, method, t + (i + j / substeps) * h, start, h / substeps)
        path.append(start)
    return torch.stack(path, 1)


def _compare(left, right, limit):
    if left.shape != right.shape:
        raise ValueError("different grids")
    delta = (left - right).abs().max().item()
    if not math.isfinite(delta) or delta > limit:
        raise ArithmeticError(f"unresolved reference disagreement {delta}")
    return delta


def _reference(plan, solver, exact, controls, checks):
    cfg = plan["analysis"]
    tight, loose = (solver(cfg["check_rtol"] * k, cfg["check_atol"] * k) for k in (1, 100))
    checks["tightening_max"] = _compare(tight, loose, cfg["reference_max"])
    truth = tight
    if exact is not None:
        checks["analytic_max"] = _compare(tight, exact, cfg["reference_max"])
        truth = exact
    checks["reference_sha256"] = tensor_hash(truth)
    checks["max_coordinate_errors"] = {
        k: (v - truth).abs().max().item() for k, v in controls.items()
    }
    return Reference(truth, checks, controls)


def clocks(plan, system, time, start, horizon=None):
    h = plan["oscillator"]["dt"]
    length = horizon or plan["oscillator"]["horizon"]

    def solve(rtol, atol):
        return adaptive(system, time, start, h, length, rtol, atol)

    exact = exact_clock(system, time, start, h, length)
    checks = {}
    if system in ("harmonic", "duffing", "pendulum"):
        E = energy(system, exact)
        checks["true_energy_drift_max"] = (E - E[:, :1]).abs().max().item()
    controls = {
        label: clock_path(system, time, start, h, length, m, k)
        for label, m, k in (("rk4", "rk4", 1), ("rk4_half", "rk4", 2), ("verlet", "verlet", 1))
    }
    return _reference(plan, solve, exact, controls, checks)


def springs(plan, batch, horizon=None):
    h = plan["graph"]["dt"]
    length = horizon or plan["graph"]["horizon"]

    def solve(rtol, atol):
        return spring_adaptive(batch, h, length, rtol, atol)

    controls = {
        label: particle_path(batch, spring_force, h, length, k)
        for label, k in (("verlet", 1), ("verlet_half", 2))
    }
    ref = _reference(plan, solve, None, controls, {})
    q, p = unpack(ref.path)
    b, s, n, d = q.shape
    u = spring_energy(q.reshape(b * s, n, d)).reshape(b, s)
    series = {
        "momentum": p.sum(-2),
        "angular_momentum": angular(q, p),
        "true_energy": u + (p.square() / batch.mass[:, None]).sum((-1, -2)) / 2,
    }
    for key, value in series.items():
        ref.checks[key + "_drift_max"] = (value - value[:, :1]).abs().max().item()
    return ref


def development_controls(plan, development):
    """Check every train and validation force and every supervised clock coordinate."""
    checks = {}
    opts = plan["oscillator"]
    for role, data in development.items():
        errors = []
        for _, batch in by_size(data["graph"]).values():
            ref = torch.from_numpy(reference_force(batch.q.numpy()))
            errors.append(_compare(spring_force(batch.q), ref, 1e-11))
        checks[role] = {"graph": max(errors)}
        for system in OSCILLATORS:
            time, path = clock_labels(system, data["oscillator"], opts)
            _, z = starts(system, data["oscillator"], opts["phases"])
            exact = exact_clock(system, time, z, opts["dt"], opts["segment"])
            checks[role][system] = _compare(path, exact, plan["analysis"]["reference_max"])
    return checks
