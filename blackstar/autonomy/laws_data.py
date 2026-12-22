"""NOETHER/COSMOS twin experiments. Independent NumPy forces and adaptive trajectories."""

import math
from collections import Counter

import numpy as np
from scipy.integrate import solve_ivp

from ..composition.design import STAGES
from ..composition.physics_data import encode_array
from ..generalization.partition import sha
from ..geometry.design import orbit
from ..jepa.design import Study as Released
from ..jepa.transfer_data import exclusions
from .design import epochs

FAMILIES = {
    "clock": ("harmonic", "hard", "soft", "damped", "driven"),
    "graph": ("pull", "core", "push", "screened"),
}


def _shape(values):
    return tuple(round(float(v / max(values)), 9) for v in sorted(values))


def previous():
    radii, shapes = exclusions()
    earlier = Released("transfer")
    for stage in STAGES:
        for part in ("development", "inputs"):
            for system, blocks in earlier.data(stage, part).items():
                for data in blocks.values():
                    rows = data if part == "inputs" else data["inputs"]
                    if system == "graph":
                        shapes.update(orbit(row) for row in rows)
                    else:
                        radii.update(row["radius"] for row in rows)
    return {round(r / 10_000, 9) for r in radii}, {_shape(s) for s in shapes}


def clock_force(q, v, t, theta):
    k, b, damping, push, c, saturation = theta.T
    return (
        -(k + b * q * q + c * q**4 + saturation * np.exp(-q * q / 2)) * q
        - damping * v
        + push * np.cos(1.75 * t)
    )


def graph_force(q, edges, theta):
    """Use one contribution per unordered link. The scored library uses directed sums."""
    out = np.zeros_like(q)
    a, b, c, d, beta = theta.T
    for i in range(q.shape[1]):
        for j in range(i + 1, q.shape[1]):
            w = edges[:, i, j]
            if not w.any():
                continue
            diff = q[:, j] - q[:, i]
            s = np.sum(diff * diff, axis=1)
            scalar = a + b * s + c / (1 + s) + d * np.exp(-beta * s)
            pair = (w * scalar)[:, None] * diff
            out[:, i] += pair
            out[:, j] -= pair
    return out


def _clock(rng, panel, probes, seen):
    q = rng.uniform(1.28, 1.58) if panel == "large" else rng.uniform(0.64, 1.15)
    v = rng.uniform(-0.6, 0.35)
    k0 = rng.uniform(0.95, 1.35)
    r = round(math.hypot(q, v), 9)
    if r in seen:
        raise ValueError("reused initial radius")
    seen.add(r)
    rows = []
    for family in ("quintic", "saturating") if panel == "novel" else FAMILIES["clock"]:
        b = g = d = c = e = 0.0
        if family == "hard":
            b = rng.uniform(0.08, 0.23)
        elif family == "soft":
            b = -rng.uniform(0.08, 0.14)
        elif family == "damped":
            g = rng.uniform(0.1, 0.25)
        elif family == "driven":
            d = rng.uniform(0.10, 0.20)
        elif family == "quintic":
            c = rng.uniform(0.025, 0.06)
        elif family == "saturating":
            e = k0 * math.exp(q * q / 2)
        k = k0 - b * q * q - c * q**4 - g * v / q + d / q if not e else 0.0
        if family == "soft" and (
            q >= math.sqrt(-k / b)
            or v * v / 2 + k * q * q / 2 + b * q**4 / 4 >= -(k * k) / (4 * b)
        ):
            raise ArithmeticError("unconfined training well")
        if k < 0 or (k and abs(k * 100 - round(k * 100)) < 1e-9):
            raise ValueError("invalid coefficient or collision with a released frequency")
        rows.append((family, [k, b, g, d, c, e]))
    extent = 2.1 if panel == "large" else 1.6
    qs = rng.uniform([-extent, -1.1, 0], [extent, 1.1, 4], (probes, 3))
    return [
        {"family": f, "theta": t, "initial": [q, v], "probes": qs, "group": sha(r)}
        for f, t in rows
    ]


def _graph(rng, panel, probes, seen):
    topology = "star" if panel == "star" else rng.choice(["path", "fork"])
    parents = {"path": [0, 1, 2, 3], "fork": [0, 1, 1, 3], "star": [0] * 5}[topology]
    n = len(parents) + 1
    radius = rng.uniform(1.32, 1.56) if panel == "large" else rng.uniform(0.85, 1.12)
    q, edges = np.zeros((n, 2)), np.zeros((n, n))
    for i, j in enumerate(parents, 1):
        phi = rng.uniform(-math.pi, math.pi)
        q[i] = q[j] + radius * np.array([math.cos(phi), math.sin(phi)])
        edges[i, j] = edges[j, i] = rng.uniform(0.6, 1.15)
    key = _shape(orbit({"q": q.tolist()}))
    if key in seen:
        raise ValueError("reused normalized graph orbit")
    seen.add(key)
    mass = rng.uniform(0.85, 1.75, (n, 1))
    p = rng.uniform(-0.28, 0.28, (n, 2))
    p -= p.mean(0)
    idx = rng.permutation(n)
    q, p, mass, edges = q[idx], p[idx], mass[idx], edges[idx][:, idx]
    q = q - (q * mass).sum(0) / mass.sum() + rng.uniform(-0.4, 0.4, 2)
    probes_q = q + rng.normal(0, 0.28, (probes, n, 2))
    k, r = rng.uniform(0.28, 0.56), rng.uniform(0.018, 0.046)
    s = radius * radius
    b = (k + rng.uniform(0.12, 0.42)) / s
    if panel == "novel":
        rows = [
            ("gaussian", [0, 0, 0, u * math.exp(beta * s), beta])
            for u in (k, -r)
            for beta in (0.25, 0.85)
        ]
    else:
        rows = zip(
            FAMILIES["graph"],
            [
                [k, 0, 0, 0, 0],
                [k - b * s, b, 0, 0, 0],
                [-r, 0, 0, 0, 0],
                [0, 0, -r * (1 + s), 0, 0],
            ],
            strict=True,
        )
    return [
        {
            "family": f,
            "theta": t,
            "initial": np.r_[q.ravel(), p.ravel()],
            "edges": edges,
            "mass": mass,
            "probes": probes_q,
            "group": sha(key),
            "topology": str(topology),
        }
        for f, t in rows
    ]


def _solve(initial, rhs, grid, ref):
    def solve(factor):
        out = solve_ivp(
            lambda t, y: rhs(t, y.reshape(initial.shape)).ravel(),
            (0.0, grid[-1]),
            initial.ravel(),
            method="DOP853",
            t_eval=grid,
            atol=ref["atol"] * factor,
            rtol=ref["rtol"] * factor,
        )
        if not out.success or len(out.t) != len(grid):
            raise ArithmeticError("failed adaptive orbit")
        return out.y.T.reshape(len(grid), *initial.shape).swapaxes(0, 1), out.nfev

    tight, calls = solve(1)
    loose, other = solve(ref["looser_factor"])
    error = float(np.abs(loose - tight).max())
    if not math.isfinite(error) or error > ref["max"]:
        raise ArithmeticError(f"reference uncertainty {error}")
    return tight, {"tightening_max": error, "batch_rhs": calls, "loose_batch_rhs": other}


def block(plan, stage, system, rng, panel, count, seen):
    graph = system == "graph"
    factory = _graph if graph else _clock
    groups = [factory(rng, panel, plan["probes"], seen) for _ in range(count)]
    rows = [r for group in groups for r in group]
    families = [r["family"] for r in rows]
    twin_size = 2 if graph else len(groups[0])
    theta, initial, probes = [
        np.asarray([r[k] for r in rows]) for k in ("theta", "initial", "probes")
    ]
    spec = plan[system]
    h = spec["window"]
    length = (
        0
        if panel in ("train", "validation")
        else plan["stages"][stage].get("length", spec["steps"])
    )
    observed = np.arange(h) * spec["spacing"]
    times = np.r_[observed, observed[-1] + np.arange(1, length + 1) * spec["dt"]]
    inputs = {"probes": probes}
    if graph:
        edges, mass = [np.asarray([r[k] for r in rows]) for k in ("edges", "mass")]
        inputs.update(edges=edges, mass=mass)

        def split(state):
            return np.split(state.reshape(len(state), -1, 2), 2, axis=1)

        def rhs(time, state):
            q, p = split(state)
            return np.concatenate([p / mass, graph_force(q, edges, theta)], axis=1).reshape(
                state.shape
            )

        target = np.stack([graph_force(q, edges, theta) for q in probes.swapaxes(0, 1)], axis=1)
    else:

        def rhs(time, state):
            q, v = state.T
            return np.stack([v, clock_force(q, v, time, theta)], axis=1)

        target = np.stack([clock_force(*x.T, theta) for x in probes.swapaxes(0, 1)], axis=1)
    path, checks = _solve(initial, rhs, times, plan["reference"])
    if graph:
        history = np.stack(
            [
                np.concatenate([*split(z), graph_force(split(z)[0], edges, theta)], axis=2)
                for z in path[:, :h].swapaxes(0, 1)
            ],
            axis=1,
        )
        checks["net_force_max"] = float(np.abs(target.sum(2)).max())
    else:
        history = np.stack(
            [
                np.column_stack([z, clock_force(*z.T, t, theta)])
                for t, z in zip(observed, path[:, :h].swapaxes(0, 1), strict=True)
            ],
            axis=1,
        )
        if "harmonic" in families:
            ids = np.array(families) == "harmonic"
            omega = np.sqrt(theta[ids, :1])
            x, v = initial[ids, :1], initial[ids, 1:]
            a = omega * times
            analytic = np.stack(
                [x * np.cos(a) + v / omega * np.sin(a), v * np.cos(a) - omega * x * np.sin(a)],
                axis=2,
            )
            checks["harmonic_max"] = float(np.abs(analytic - path[ids]).max())
            if checks["harmonic_max"] > plan["reference"]["max"]:
                raise ArithmeticError("harmonic oracle mismatch")
    # Make the ambiguity exact at the byte level. Remove only roundoff in the common force.
    starts = np.repeat(history[::twin_size, 0], twin_size, axis=0)
    checks["twin_roundoff_max"] = float(np.abs(starts - history[:, 0]).max())
    if checks["twin_roundoff_max"] > 1e-12:
        raise ArithmeticError("first observation distinguishes twins")
    history[:, 0] = starts
    if panel == "noise":
        forces = history[..., 4:] if graph else history[..., 2:]
        noise = rng.normal(0, plan["noise"], forces.shape)
        noise[:, 0] = np.repeat(noise[::twin_size, 0], twin_size, axis=0)
        forces += noise
    inputs["history"] = history
    public = {k: encode_array(v) for k, v in inputs.items()}
    answer = {"forces": encode_array(target)}
    if length:
        answer.update(
            names=families,
            coefficients=encode_array(theta),
            states=encode_array(path[:, h - 1 :]),
            groups=[r["group"] for r in rows],
            twins=twin_size,
        )
    # Each conservative coefficient tuple is unique within and across families.
    checks.update(
        groups=count,
        episodes=len(rows),
        counts=dict(Counter(families)),
        twins=twin_size,
        groups_sha256=sha([r["group"] for r in rows]),
    )
    if graph:
        checks["topology"] = dict(Counter(g[0]["topology"] for g in groups))
    return public, answer, checks, [tuple(v) for v in theta.tolist()]


def design(plan):
    radii, shapes = previous()
    prior = [len(radii), len(shapes)]
    laws = set()
    result, audit = {}, {"prior_radii_shapes": prior}
    for stage in STAGES:
        stage_spec = plan["stages"][stage]
        rng = np.random.default_rng(stage_spec["draw"])
        dev, inputs, labels = {}, {}, {}
        audit[stage] = {}
        for system, seen in (("clock", radii), ("graph", shapes)):
            dev[system], inputs[system], labels[system], audit[stage][system] = {}, {}, {}, {}
            count = stage_spec["train"] // len(FAMILIES[system])
            for panel in ("train", "validation", *plan[system]["panels"]):
                groups = {"train": count, "validation": stage_spec["valid_groups"]}.get(
                    panel, stage_spec["groups"]
                )
                cases, ref, checks, params = block(
                    plan, stage, system, rng, panel, groups, seen
                )
                if len(set(params)) != len(params) or not laws.isdisjoint(params):
                    raise ValueError("reused complete law coefficients")
                laws.update(params)
                audit[stage][system][panel] = checks
                if panel in ("train", "validation"):
                    dev[system][panel] = {"inputs": cases, "forces": ref["forces"]}
                else:
                    inputs[system][panel], labels[system][panel] = cases, ref
        result[stage + "_development"] = dev
        inputs["length"] = {
            system: stage_spec.get("length", plan[system]["steps"]) for system in FAMILIES
        }
        result[stage + "_test"] = inputs
        result[stage + "_reference"] = labels
        cfg = plan["training"]
        result[stage + "_banks"] = {
            str(s): epochs(
                stage_spec["train"], cfg["batch"], stage_spec.get("steps", cfg["steps"]), s
            )
            for s in stage_spec["seeds"]
        }
    audit["unique_coefficients"] = len(laws)
    audit["new_radii_shapes"] = [len(radii) - prior[0], len(shapes) - prior[1]]
    return result, audit
