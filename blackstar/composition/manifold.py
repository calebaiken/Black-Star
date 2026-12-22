"""Deterministic free motion. Freeze both analytic and adaptive checks before any scoring."""

import argparse
import itertools
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ..generalization.partition import sha
from ..geometry.records import publish, read, require_hash
from ..geometry.riemannian import MetricMechanics
from ..geometry.round import Round
from ..geometry.tasks import memory_check
from .analysis import table
from .physics_data import decode_array, encode_array

ROOT = Path("results/composition/manifold")
CONFIG = Path("configs/composition_manifold.json")
METHODS = ("ambient", "project", "speed", "intrinsic", "atlas_rk4")


def _draw(rng, dim, plan):
    r = rng.uniform(*plan["radius_range"])
    omega = rng.choice((-1, 1)) * rng.uniform(*plan["rate_range"])
    # Two random orthonormal directions. Their choice only orients a single orbit.
    axes = np.array([[rng.gauss(0, 1), rng.gauss(0, 1)] for _ in range(dim + 1)])
    u, v = np.linalg.qr(axes)[0].T
    return {"dimension": dim, "radius": r, "x": (r * u).tolist(), "v": (r * omega * v).tolist()}


def reference(source, length, duration, tolerance, *, rtols=(1e-13, 1e-12)):
    """FP64 control for the registered domain, up to 64 radians of free motion."""
    from scipy.integrate import solve_ivp

    if (
        type(length) is not int
        or not 1 <= length <= 256
        or not 0 < duration <= 4
        or not 0 < tolerance < 1
        or not isinstance(rtols, (tuple, list))
        or len(rtols) != 2
        or not 0 < rtols[0] < rtols[1] < 1
    ):
        raise ValueError("invalid reference horizon or tolerances")
    # Check the assumptions independently of the chart implementation. Otherwise
    # even two matching solvers could start on the wrong sphere (e.g. at rest).
    dim, radius = source["dimension"], source["radius"]
    x, v = (np.asarray(source[k], dtype=np.float64) for k in ("x", "v"))
    if (
        type(dim) is not int
        or dim not in (1, 2)
        or x.shape != (dim + 1,)
        or v.shape != x.shape
        or type(radius) not in (int, float)
        or not 1e-6 <= radius <= 1e6
        or not np.isfinite(x).all()
        or not np.isfinite(v).all()
        or not math.isfinite(np.linalg.norm(v))
        or np.linalg.norm(v) / radius * duration > 64
        or not math.isclose(np.linalg.norm(x), radius, rel_tol=1e-12)
        or abs(np.dot(x, v)) > 1e-12 * radius * np.linalg.norm(v)
    ):
        raise ValueError("expected a tangent initial condition on the stated sphere")
    t = np.linspace(0, duration, length + 1)
    rate = np.linalg.norm(v) / source["radius"]
    # Solve each Cartesian component as an independent complex oscillator.
    z = np.exp(-1j * rate * t[:, None]) * (x + 1j * v / (rate or 1.0))
    exact = np.column_stack((z.real, rate * z.imag))
    exact[0] = np.concatenate([x, v])

    def rhs(_, state):
        y, w = np.split(state, 2)
        return np.concatenate((w, -np.dot(w, w) * y / source["radius"] ** 2))

    def solve(tol):
        ivp = solve_ivp(
            rhs, (0, duration), exact[0], method="DOP853", t_eval=t, rtol=tol, atol=tol / 100
        )
        if not ivp.success or ivp.t.shape != t.shape:
            raise ArithmeticError("unresolved manifold reference")
        return ivp.y.T, ivp.nfev

    tight, calls = solve(rtols[0])
    loose, other = solve(rtols[1])
    gap = float(np.max(abs(exact - tight)))
    change = float(np.max(abs(loose - tight)))
    if not (gap <= tolerance and change <= tolerance):
        raise ArithmeticError(f"reference tolerance exceeded {gap=} {change=}")
    return {
        "states": encode_array(exact),
        "gap": gap,
        "change": change,
        "calls": calls,
        "loose_calls": other,
    }


def freeze(destination):
    cfg = read(CONFIG)
    destination.mkdir(parents=True, exist_ok=False)
    records = {}
    used_radii = set()
    for stage, options in cfg["stages"].items():
        spec = {**cfg, **options}
        inputs, labels = [], []
        for seed in options["seeds"]:
            rng = random.Random(seed)
            for dim in (1, 2):
                for j in range(options["groups_per_dimension"]):
                    start = _draw(rng, dim, cfg)
                    key = round(start["radius"], 10)
                    if key in used_radii:
                        raise ValueError("possible orientation duplicate")
                    used_radii.add(key)
                    inputs.append({"key": f"{seed}/{dim}/{j}", "seed": seed, "source": start})
                    labels.append(
                        reference(
                            start, max(spec["steps"]), spec["duration"], cfg["reference_max"]
                        )
                    )
        payload = {"inputs": inputs, "labels": labels}
        publish(destination / f"{stage}.json.gz", payload)
        records[stage] = sha(payload)
    manifest = {
        "config_sha256": sha(cfg),
        "distinct_radii": len(used_radii),
        "records": records,
    }
    publish(destination / "index.json", manifest)
    return manifest


def _local(sphere, u):
    # Maximize angular distance to the excluded seam, or the nearer pole for x>=0.
    if sphere.dimension == 1:
        return int(u.base[0] < 0)

    def margin(j):
        x, y, _ = u.base.roll(-j)
        return y.abs() if x < 0 else torch.hypot(x, y)

    return max(range(3), key=margin)


@torch.no_grad()
def roll(source, steps, duration, method):
    """No reference values enter a free prediction."""
    if method not in METHODS or type(steps) is not int or not 1 <= steps <= 256:
        raise ValueError("invalid geodesic method or step count")
    if not (math.isfinite(duration) and 0 < duration <= 4):
        raise ValueError("invalid horizon")
    sphere = Round(source["dimension"], source["radius"])
    x, v = (torch.tensor(source[k], dtype=torch.float64) for k in ("x", "v"))
    u = sphere.tangent(x, v)
    states = [torch.cat((x, v))]
    dt = duration / steps
    speed = v.norm()
    path = []
    for _ in range(steps):
        if method == "ambient":
            x = x + dt * v
        else:
            if method == "intrinsic":
                u = sphere.advance(u, dt)
            elif method == "atlas_rk4":
                patch = _local(sphere, u)
                path.append(patch)
                chart = sphere.chart(patch)
                q, w = chart.pull(u)
                model = MetricMechanics(chart.metric)
                u = chart.push(*model.step(q, w, dt))
            else:
                y = sphere.retract(x, sphere.tangent(x, dt * v))
                u = sphere.project(y, v)
                if method == "speed" and speed > 0:
                    u = sphere.tangent(y, u.vector * (speed / u.vector.norm()))
            x, v = u.base, u.vector
        states.append(torch.cat((x, v)))
    return torch.stack(states), sum(a != b for a, b in itertools.pairwise(path))


def metrics(y, reference, radius, method):
    if (
        method not in METHODS
        or not math.isfinite(radius)
        or radius <= 0
        or y.shape != reference.shape
        or y.ndim != 2
        or y.size(0) < 2
        or y.size(1) not in (4, 6)
        or not torch.isfinite(reference).all()
        or not reference[1:].norm() > 0
    ):
        raise ValueError("invalid path or reference")
    x, v = y.chunk(2, dim=1)
    target = reference[:, : len(x[0])]
    if not torch.isfinite(y).all() or not torch.equal(y[0], reference[0]):
        raise ValueError("invalid free trajectory")
    energy = v.square().sum(1) / 2
    result = {
        "first_rmse": float((y[1] - reference[1]).square().mean().sqrt()),
        "state_rmse": float((y[1:] - reference[1:]).square().mean().sqrt()),
        "nrmse": float((y[1:] - reference[1:]).norm() / reference[1:].norm()),
        "radial_max": float((x.norm(dim=1) / radius - 1).abs().max()),
        "tangency_max": float((x * v).sum(1).abs().max() / radius**2),
        "energy_drift": float((energy[1:] - energy[0]).abs().mean()),
        "speed_ratio": float(v[-1].norm() / v[0].norm()) if v[0].norm() > 0 else None,
        "final_distance": None,
    }
    if method != "ambient":
        sphere = Round(x.shape[1] - 1, radius)
        result["final_distance"] = float(sphere.distance(x[-1], target[-1]))
    return result


def contrast(scores, spec, first, second):
    """Resample independent seed blocks, keeping both dimensions and all paired starts."""
    means = []
    for seed in spec["seeds"]:
        ids = [
            r["key"]
            for r in scores
            if r["seed"] == seed
            and r["method"] == first
            and r["steps"] == spec["primary_steps"]
        ]
        if len(set(ids)) != 2 * spec["groups_per_dimension"]:
            raise ValueError("missing geodesic pairs")
        arms = []
        for method in (first, second):
            selected = {
                r["key"]: r["nrmse"]
                for r in scores
                if r["steps"] == spec["primary_steps"] and r["method"] == method
            }
            arms.append(math.fsum(selected[k] for k in ids) / len(ids))
        means.append(arms)
    a, b = np.array(means).T
    d = a - b
    # n=5 gives 3125 ordered resamples.
    draws = np.array(list(itertools.product(d, repeat=len(d)))).mean(1)
    return {
        "first": first,
        "second": second,
        "first_mean": float(a.mean()),
        "second_mean": float(b.mean()),
        "mean": float(d.mean()),
        "seed_differences": dict(zip(map(str, spec["seeds"]), d.tolist(), strict=True)),
        "sd": float(d.std(ddof=1)) if len(d) > 1 else None,
        "interval": np.quantile(draws, [0.025, 0.975]).tolist() if len(d) > 1 else None,
        "supported": bool(d.mean() < 0) if len(d) > 1 else None,
    }


def evaluate(stage, output, design=ROOT / "design", *, archive=None):
    config = read(CONFIG)
    lock = read(design / "index.json")
    require_hash(config, lock["config_sha256"], "manifold protocol")
    if stage not in config["stages"] or tuple(config["methods"]) != METHODS:
        raise ValueError("unknown panel or methods")
    spec = {**config, **config["stages"][stage]}
    torch.set_num_threads(spec["threads"])
    data = read(design / f"{stage}.json.gz")
    require_hash(data, lock["records"][stage], "initial states and reference labels")
    scores = []
    paths = {}
    start = time.process_time()
    for case, label in zip(data["inputs"], data["labels"], strict=True):
        src = case["source"]
        for steps in spec["steps"]:
            stride = max(spec["steps"]) // steps
            target = decode_array(label["states"])[::stride]
            for method in spec["methods"]:
                cpu = time.process_time()
                states, changes = roll(src, steps, spec["duration"], method)
                cost = time.process_time() - cpu
                key = f"{case['key']}/{steps}/{method}"
                paths[key] = encode_array(states)
                scores.append(
                    {
                        "key": case["key"],
                        "seed": case["seed"],
                        "dimension": src["dimension"],
                        "method": method,
                        "steps": steps,
                        "chart_switches": changes,
                        **metrics(states, target, src["radius"], method),
                        "cpu_s": cost,
                    }
                )
    output.mkdir(parents=True, exist_ok=False)
    if archive is not None:
        publish(archive, paths)
    table(output / "paths.csv", scores)
    worst = max(r["nrmse"] for r in scores if r["method"] == "intrinsic")
    report = {
        "stage": stage,
        "design_sha256": sha(lock),
        "paths": len(scores),
        "paths_sha256": sha(paths),
        "inputs": len(data["inputs"]),
        "seeds": spec["seeds"],
        "cpu_s": time.process_time() - start,
        "peak_bytes": memory_check(),
        "intrinsic_max": worst,
        "within_limit": worst <= spec["intrinsic_max"],
        "reference_max": max(v["gap"] for v in data["labels"]),
        "tightening_max": max(v["change"] for v in data["labels"]),
        "reference_calls": sum(v["calls"] + v["loose_calls"] for v in data["labels"]),
        "score_sha256": sha([{k: v for k, v in r.items() if k != "cpu_s"} for r in scores]),
        "primary": {
            "C1": contrast(scores, spec, "intrinsic", "project"),
            "C2": contrast(scores, spec, "speed", "project"),
        },
    }
    publish(output / "analysis.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("freeze", "smoke", "pilot", "confirm"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--archive", type=Path, help="write raw trajectories under runs/")
    args = parser.parse_args()
    if args.stage == "freeze":
        print(freeze(args.output))
    else:
        print(evaluate(args.stage, args.output, archive=args.archive))


if __name__ == "__main__":
    main()
