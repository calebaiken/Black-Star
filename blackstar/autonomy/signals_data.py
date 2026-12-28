"""Hold out entire harmonic orbits. Only the initial observation and exogenous inputs are public."""

import math
import random

import numpy as np

from ..composition.design import STAGES
from ..composition.physics_data import _clocks, clock_input, decode_array, encode_array
from ..composition.physics_reference import _difference, clocks
from ..generalization.partition import sha
from ..jepa.design import banks
from .laws_data import _solve, previous


def block(plan, stage, rows, development=False, forced=False):
    cfg = plan["stages"][stage]
    steps = 32 if development else cfg.get("horizon", plan["clock"]["horizon"])
    specs = {**plan, "stages": {stage: {"horizon": steps}}}
    reference, check = clocks(rows, "variable", specs, stage, False)
    y = decode_array(reference["states"]).numpy()
    start, k = clock_input(rows, "variable")
    params = np.repeat([[r.get("cos", 0), r.get("sin", 0)] for r in rows], 4, axis=0).astype(
        float
    )
    z = start.numpy()
    if forced:
        # Q'=omega P, P'=-omega Q + A cos(nu t)-B sin(nu t), nu=2.3.
        # Verify superposition against an independently integrated forced ODE.
        a, b = params.T
        omega = k.numpy().ravel() ** 0.5
        nu = 2.3
        grid = np.arange(steps + 1) * plan["clock"]["dt"]
        angle = nu * grid
        f = a[:, None] * np.cos(angle) - b[:, None] * np.sin(angle)
        g = a[:, None] * np.sin(angle) + b[:, None] * np.cos(angle)
        shift = np.stack([omega[:, None] * f, -nu * g], axis=2) / (
            k.numpy()[:, :, None] - nu**2
        )
        y += shift
        z = z + shift[:, 0]

        def rhs(t, state):
            q, p = state.T
            return np.column_stack(
                [omega * p, -omega * q + a * np.cos(nu * t) - b * np.sin(nu * t)]
            )

        tight, details = _solve(z, rhs, grid, plan["reference"])
        check["driven"] = details
        check["forced_analytic_max"] = _difference(tight, y, plan["reference"]["max"])
    ids = [str(r["radius"]) for r in rows]
    check.update(groups=len(rows), group_sha256=sha(ids), levels=sorted({r["k"] for r in rows}))
    return (
        {
            "start": encode_array(z),
            "k": encode_array(k),
            "drive": encode_array(params),
            "steps": steps,
        },
        {"states": encode_array(y), "groups": ids},
        check,
    )


def design(plan):
    radii, _ = previous()
    seen = {round(r * 10000) for r in radii}
    audit = {"prior_radii": len(seen)}
    records = {}
    for stage in STAGES:
        cfg = plan["stages"][stage]
        rng = random.Random(cfg["draw"])
        parts = _clocks(rng, cfg, seen, "variable")
        pool = [i for i in range(4000, 10001) if i % 500 and i not in seen]
        reserved = rng.sample(pool, cfg["clock"])
        seen.update(reserved)
        drive = []
        for i, r in enumerate(reserved):
            a = rng.uniform(0.20, 0.40)
            phi = rng.random() * 2 * math.pi
            drive.append(
                {
                    "radius": r,
                    "phase": rng.randrange(1_000_000),
                    "k": (64, 81, 121, 144)[i % 4],
                    "drive": 0,
                    "cos": a * math.cos(phi),
                    "sin": a * math.sin(phi),
                }
            )
        parts["forced"] = drive
        info = audit[stage] = {}
        dev, inputs, labels = {}, {}, {}
        for panel, rows in parts.items():
            training = panel in ("train", "validation")
            x, y, info[panel] = block(plan, stage, rows, training, panel == "forced")
            if training:
                dev[panel] = {"inputs": x, "states": y["states"]}
            else:
                inputs[panel], labels[panel] = x, y
        records[stage + "_development"] = dev
        records[stage + "_test"] = inputs
        records[stage + "_reference"] = labels
        records[stage + "_banks"] = banks(plan, stage, [i // 4 for i in range(cfg["train"])])
    audit["new_radii"] = len(seen) - audit["prior_radii"]
    return records, audit
