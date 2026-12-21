"""Exploratory after both stages. Does a smaller step undo the Duffing excursions?"""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch

from blackstar.geometry.confinement import verify_escape
from blackstar.geometry.records import configuration, locked, publish
from examples.check_geometry_paths import oscillator_grid
from examples.review_geometry import ROOT, file_digest, load, require


def potential(parameters, q):
    """Independent NumPy forward differentiation of the saved tanh MLP."""
    x = np.asarray(q, dtype=np.float64)[..., None]
    tangent = np.ones_like(x)
    for i in [0, 2, 4]:
        weights = parameters[f"{i}.weight"].numpy().T
        x, tangent = x @ weights, tangent @ weights
        if i != 4:
            x = np.tanh(x + parameters[f"{i}.bias"].numpy())
            tangent *= 1 - x * x
    return x[..., 0], tangent[..., 0]


def verlet(parameters, initial, divisions):
    """Velocity Verlet in second-order form, sampling every original step."""
    q, p = initial.T
    h = 0.1 / divisions
    force = -potential(parameters, q)[1]
    result = [initial]
    for _ in range(192):
        for _ in range(divisions):
            q = q + h * p + 0.5 * h * h * force
            new_force = -potential(parameters, q)[1]
            p = p + h / 2 * (force + new_force)
            force = new_force
        result.append(np.stack([q, p], axis=-1))
    return np.stack(result, axis=1)


def adaptive(parameters, initial, rtol):
    from scipy.integrate import solve_ivp

    def rhs(t, z):
        return z[1], -potential(parameters, z[0])[1]

    times = np.arange(193) * 0.1
    sol = solve_ivp(
        rhs, (0, times[-1]), initial, method="DOP853", rtol=rtol, atol=rtol * 0.01, t_eval=times
    )
    require(sol.success and sol.y.shape == (2, 193), "adaptive learned path unavailable")
    return sol.y.T


def duffing_energy(q, p):
    return (2 * p * p + 2 * q * q + q**4) / 4


def summary(paths):
    q, p = paths.transpose(2, 0, 1)
    energy = duffing_energy(q, p)
    drift = np.abs(energy[:, 1:] - energy[:, :1]).mean(axis=1)
    return {
        "views": len(paths),
        "max_abs_q": float(np.abs(q).max()),
        "mean_true_drift": float(drift.mean()),
        "median_true_drift": float(np.median(drift)),
        "max_true_drift": float(drift.max()),
    }


def witness(parameters, path):
    initial = path[0]
    q, p = map(Fraction, initial.tolist())
    bound = duffing_energy(Fraction(9, 5), Fraction(0))
    # This bound uses the exact same initial binary fractions as the learned ODE.
    require(duffing_energy(q, p) < bound, "true orbit bound failed")
    certificate = verify_escape(parameters, *initial.tolist())
    coarse = adaptive(parameters, initial, 1e-10)
    refined = adaptive(parameters, initial, 1e-12)
    return {
        "initial": initial.tolist(),
        "true_energy_fraction": str(duffing_energy(q, p)),
        "true_energy_at_abs_q_1_8_and_rest": str(bound),
        "continuous_learned": certificate.to_dict(),
        "adaptive_final": refined[-1].tolist(),
        "adaptive_tightening": float(np.abs(coarse - refined).max()),
        "discrete_max_gaps_to_adaptive": {
            str(k): float(np.abs(temporal - refined).max())
            for k, temporal in [
                (1, path),
                (2, verlet(parameters, initial[None], 2)[0]),
                (4, verlet(parameters, initial[None], 4)[0]),
            ]
        },
    }


def audit(archive, stage):
    plan = configuration()["study"][stage]
    folder = ROOT / stage
    tables = folder / "evaluation"
    original = load(tables / "trajectories.json.gz")["duffing"]["models"]
    fits = load(folder / "training.json.gz")
    rows = locked(stage + "_test")["ood"]["oscillator"]
    initial, _ = oscillator_grid("duffing", rows)
    f = archive / f"score-{stage}" / "duffing.pt"
    record = load(tables / "analysis.json")["manifest"]["systems"]["duffing"]
    require(file_digest(f) == record["trajectory_file_sha256"], "trajectory file changed")
    paths = torch.load(f, weights_only=True, map_location="cpu")
    evidence = {}
    for method in ["symplectic", "symplectic_phase"]:
        all_paths = {k: [] for k in (1, 2, 4)}
        result = {"seeds": {}}
        best = -1.0
        for seed in plan["seeds"]:
            key = f"duffing_{method}-{seed}"
            file = archive / stage / key / "last.pt"
            expected = fits[key]["checkpoints"]["last"]["file_sha256"]
            require(file_digest(file) == expected, "checkpoint changed")
            state = torch.load(file, weights_only=True, map_location="cpu")["model"]
            require(all(k.startswith("net.potential.") for k in state), "unknown parameter")
            parameters = {k.removeprefix("net.potential."): v for k, v in state.items()}
            data = paths[key]["300_ood"]["path"].numpy()
            np.testing.assert_allclose(data[:, 0], initial, atol=1e-12, rtol=1e-12)
            measures = {}
            for k, saved in all_paths.items():
                numerical = verlet(parameters, data[:, 0, :], k)
                if k == 1:
                    measures["archived_max_gap"] = float(np.abs(numerical - data).max())
                    np.testing.assert_allclose(numerical, data, rtol=1e-9, atol=1e-9)
                    numerical = data
                saved.append(numerical)
                measures[str(k)] = summary(numerical)
            first = original[method][str(seed)]["last"]["ood"]
            np.testing.assert_allclose(
                measures["1"]["mean_true_drift"],
                np.mean(first["true_energy_drift"]),
                rtol=1e-12,
                atol=1e-12,
            )
            result["seeds"][str(seed)] = measures
            peaks = np.abs(data[:, :, 0]).max(axis=1)
            if peaks.max() > best:
                best = float(peaks.max())
                i = int(np.argmax(peaks))
                case = (parameters, data[i])
                result["selected"] = {
                    "seed": seed,
                    "view_index": i,
                    "amplitude": rows[i // 4]["radius"] / 10000,
                    "checkpoint_sha256": expected,
                }
        result["selected"].update(witness(*case))
        result["pooled_descriptive"] = {
            str(k): summary(np.concatenate(values)) for k, values in all_paths.items()
        }
        evidence[method] = result
    return {
        "status": "exploratory after both stages were scored",
        "stage": stage,
        "split": "ood",
        "selection": "largest absolute displacement over all 300-update views per arm and stage",
        "step": "0.1 divided by the key, sampled every 0.1 from t=0 to 19.2",
        "scope": "same initial states and coefficients, no refitting, views and seeds are dependent",
        "results": evidence,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("pilot", "confirm"))
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = audit(args.archive, args.stage)
    publish(args.destination, data)
    for method, row in data["results"].items():
        print(method, row["selected"]["continuous_learned"]["outcome"].value)
        print(row["pooled_descriptive"])
