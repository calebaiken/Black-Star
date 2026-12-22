"""Recalculate physical observables on the raw rollouts in NumPy.

No networks or integrators run here. Unordered particle pairs, complex phases, initial
rotation angles and sampled true energies are reconstructed from saved states.
"""

import base64

import numpy as np

from .composition_checks import close, identical
from .repeat_composition import read, require


def decode(record):
    x = np.frombuffer(base64.b64decode(record["f64"], validate=True), "<f8")
    require(np.isfinite(x).all(), "nonfinite trajectory")
    return x.reshape(record["shape"])


def rms(x):
    return np.sqrt((x * x).reshape(len(x), -1).mean(1))


def drift(y):
    return abs(y[:, 1:] - y[:, 0, None]).mean(1)


def states(path, truth):
    identical(path.shape, truth.shape, "path shape")
    close(path[:, 0], truth[:, 0], "initial data", tol=1e-11)
    out = {}
    for key, times in (("one_step", slice(1, 2)), ("state", slice(1, None))):
        ref = truth[:, times]
        error = rms(ref - path[:, times])
        out[key + "_rmse"] = error
        out[key + "_nrmse"] = error / np.maximum(1e-12, rms(ref))
    return out


def graph(path, truth, rows):
    result = states(path, truth)
    n = len(rows[0]["q"])
    q, p = np.split(path, 2, axis=-1)
    q, p = [x.reshape(len(x), len(x[0]), n, 2) for x in (q, p)]
    close(q[:, 0], np.array([r["q"] for r in rows]) / 10000, "graph initial q")
    close(p[:, 0], np.array([r["p"] for r in rows]) / 10000, "graph initial p")
    # The spread diagnostic for the restoring intervention is checked separately.
    total = p.sum(2)
    result["momentum_drift"] = np.linalg.norm(total[:, 1:] - total[:, :1], axis=2).mean(1)
    result["angular_momentum_drift"] = drift(
        (q[:, :, :, 0] * p[:, :, :, 1] - q[:, :, :, 1] * p[:, :, :, 0]).sum(2)
    )
    energies = []
    for r, position, momentum in zip(rows, q, p, strict=True):
        masses = np.asarray(r["mass"]) / 10000
        energy = (np.square(momentum).sum(2) / (2 * masses)).sum(1)
        a = r["alpha2"] / 2
        for i, j, w in r["edges"]:
            s = ((position[:, i] - position[:, j]) ** 2).sum(1)
            if r["law"] == "exponential":
                integral = (1 - np.exp(-a * s)) / a
            elif a == 1:
                integral = np.log(1 + s)
            else:
                integral = ((1 + s) ** (1 - a) - 1) / (1 - a)
            energy += (w / 10000) * (0.1 * s + 0.4 * integral)
        energies.append(energy)
    result["true_energy_drift"] = drift(np.array(energies))
    return result


def clock(system, method, path, truth, section, cfg):
    result = states(path, truth)
    state, target = [x[:, :, 0] - 1j * x[:, :, 1] for x in (path, truth)]
    h = cfg["dt"]
    rad, ref = abs(state), abs(target)
    ok = (rad > 1e-6) & (ref > 1e-6)
    require((ref > 1e-6).all(), "undefined reference phase")
    chord = 2 - 2 * np.cos(np.angle(state * target.conjugate()))
    result["circular_mse"] = np.where(ok, chord, 4.0)[:, 1:].mean(1)
    result["radial_mse"] = np.square(rad - ref)[:, 1:].mean(1) / 2
    result["phase_coverage"] = ok[:, 1:].mean(1)
    theta = [np.unwrap(np.angle(x), axis=1) for x in (state, target)]
    winding = ok.all(1)
    for angles in theta:
        winding &= (np.abs(np.diff(angles, axis=1)) < np.pi / 2).all(1)
    result["winding_resolved"] = winding
    unwrapped = np.subtract(*theta)
    phase = unwrapped[:, -1] - unwrapped[:, 0]
    result["phase_drift"] = np.where(winding, phase, np.nan)
    result["frequency_error"] = abs(result["phase_drift"]) / ((state.shape[1] - 1) * h)
    energy = np.square(rad) / 2
    if system == "duffing":
        peak = abs(state.real).max(1)
        result["peak_q"] = peak
        result["excursion"] = peak > cfg["excursion"]
        energy += state.real**4 / 4
    else:
        omega = np.repeat(np.sqrt([row["k"] / 100 for row in section["inputs"]]), 4)
        result["action_drift"] = drift(energy)
        energy *= omega[:, None]
        # The Verlet controls use the true vector-field rate, not a fitted angle.
        rate = (
            omega if method in ("verlet", "half") else np.angle(state[:, 1] / state[:, 0]) / h
        )
        result["rate_error"] = abs(rate - omega)
        result["rate"] = rate
    result["true_energy_drift"] = drift(energy)
    return result


def regrade(data, jobs, root, analysis, config):
    samples = read(root / "trajectories.json.gz")
    n = 0
    for name, raw in jobs:
        followup = config["study"] == "restoring"
        if followup:
            raw = {"system": "graph", "variants": raw}
        system = raw["system"]
        for variant, output in raw["variants"].items():
            sample = samples.pop(variant if followup else name + "/" + variant)
            for split, panel in output["panels"].items():
                identical(
                    {k: v for k, v in panel.items() if k not in ("paths", "witness")},
                    sample["panels"][split],
                    "public trajectory values",
                )
                if "paths" not in panel:
                    continue
                section = data[system][split]
                offset = 0
                for array in panel["paths"]:
                    x = decode(array)
                    if system == "graph":
                        count = x.shape[-1] // 4
                        targets = section["targets"][str(count)]
                        part = section["inputs"][offset : offset + len(x)]
                        values = graph(x, decode(targets["states"]), part)
                        if "ambiguity_bound" in panel["metrics"]:
                            y = decode(targets["paired"])
                            values["counterfactual_rmse"] = rms(x[:, 1:] - y[:, 1:])
                            values["ambiguity_bound"] = (
                                rms(decode(targets["states"])[:, 1:] - y[:, 1:]) / 2
                            )
                    else:
                        y = decode(section["targets"]["states"])
                        values = clock(system, variant, x, y, section, config["clock"])
                    if "spread_ratio" in panel["metrics"]:
                        q = x[:, :, : x.shape[2] // 2].reshape(len(x), x.shape[1], -1, 2)
                        spread = np.linalg.norm(q - q.mean(axis=2, keepdims=True), axis=(2, 3))
                        values["spread_ratio"] = spread.max(1) / spread[:, 0]
                    for metric, nums in values.items():
                        target = panel["metrics"][metric][offset : offset + len(x)]
                        finite = np.isfinite(nums)
                        identical(
                            finite.tolist(), [v is not None for v in target], "phase resolution"
                        )
                        close(
                            nums[finite],
                            np.asarray(target, float)[finite],
                            name + " " + metric,
                            tol=5e-10,
                        )
                    offset += len(x)
                    n += len(x)
                identical(offset, len(panel["metrics"]["state_rmse"]), "number of rollouts")
    require(not samples, "missing trajectories")
    identical(n, analysis["trajectories_excluding_aliases"], "number of views")
    return f"State and invariant diagnostics reconstructed for {n} trajectories"
