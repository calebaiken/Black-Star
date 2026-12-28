"""Independent NumPy recount from saved states, without importing any Black Star modules."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from .review_geometry import CLAIMS, ROOT, differences, file_digest, load, require


def centered_force(x):
    """Use central moments instead of building any edges or differentiating an energy."""
    u = x - x.mean(axis=1, keepdims=True)
    n = u.shape[1]
    lengths = (u**2).sum(axis=-1, keepdims=True)
    scatter = u.transpose(0, 2, 1) @ u
    third = (lengths * u).sum(axis=1, keepdims=True)
    cubics = third - u * (n * lengths + lengths.sum(axis=1, keepdims=True)) - 2 * u @ scatter
    return 0.1 * cubics - 0.4 * n * u


def spring_grid(descriptors):
    x, p, m = (
        np.array([row[key] for row in descriptors]) / 10000 for key in ("q", "p", "mass")
    )

    def law(t, z):
        r, k = z.reshape(len(x), 2, -1, 2).transpose(1, 0, 2, 3)
        return np.stack((k / m[..., None], centered_force(r)), axis=1).reshape(len(x), -1)

    return np.stack((x, p), axis=1).reshape(len(x), -1), law


def oscillator_grid(name, groups):
    a, phase, drive = np.repeat([[r["radius"], r["phase"], r["drive"]] for r in groups], 4, 0).T
    a = a / 10000
    phi = math.tau * phase / 1e6 + np.tile(np.arange(4) * math.pi / 2, len(groups))
    q = a * np.cos(phi)
    v = -a * np.sin(phi)
    if name == "duffing":
        v *= np.sqrt(1 + (q**2 + a**2) * 0.5)
    elif name == "pendulum":
        v = np.sign(v) * np.sqrt(np.maximum(0, 2 * (np.cos(q) - np.cos(a))))

    def law(t, z):
        x, y = z.T
        f = -x
        if name == "duffing":
            f -= x**3
        if name == "pendulum":
            f = -np.sin(x)
        if name == "damped":
            f -= y / 5
        if name == "driven":
            f += 0.3 * np.cos(2 * t + math.tau * drive / 1e6)
        return np.stack([y, f], axis=-1)

    return np.stack([q, v], axis=-1), law


def reference(start, law, dt, count, substeps):
    """Vectorized fixed grid RK4; a separate clock and algebra from the production solvers."""
    dt0 = dt / substeps
    z = start
    path = [z]
    for i in range(count * substeps):
        t = i * dt0
        a = law(t, z)
        b = law(t + dt0 / 2, z + dt0 * a / 2)
        c = law(t + dt0 / 2, z + dt0 * b / 2)
        d = law(t + dt0, z + dt0 * c)
        z = z + dt0 * (a + 2 * (b + c) + d) / 6
        if (i + 1) % substeps == 0:
            path.append(z)
    return np.stack(path, axis=1)


def errors(name, path, truth):
    np.testing.assert_allclose(path[:, 0], truth[:, 0], atol=1e-11, rtol=1e-11)
    fields = {}
    for metric, s in (("one_step", slice(1, 2)), ("state", slice(1, None))):
        x, y = path[:, s], truth[:, s]
        err = np.sqrt(((x - y) ** 2).mean((1, 2)))
        fields[metric + "_rmse"] = err
        fields[metric + "_nrmse"] = err / np.sqrt((y**2).mean((1, 2)))

    def drift(z):
        return np.abs(z[:, 1:] - z[:, :1]).mean(axis=1)

    if name == "graph":
        q, p = path.reshape(*path.shape[:2], 2, -1, 2).transpose(2, 0, 1, 3, 4)
        z = (p[..., 0] + 1j * p[..., 1]).sum(axis=-1)
        fields["momentum_drift"] = drift(z)
        fields["angular_momentum_drift"] = drift(
            ((q[..., 0] - 1j * q[..., 1]) * (p[..., 0] + 1j * p[..., 1])).imag.sum(-1)
        )
    else:
        q, v = path.transpose(2, 0, 1)
        proposed = q - 1j * v
        target = truth[:, :, 0] - 1j * truth[:, :, 1]
        a, b = proposed[:, 1:], target[:, 1:]
        fields["radial_mse"] = ((np.abs(a) - np.abs(b)) ** 2).mean(1) / 2
        fields["angular_mse"] = (np.abs(a) * np.abs(b) - np.real(a * np.conj(b))).mean(1)
        score = 4 * np.sin(np.angle(a * np.conj(b)) / 2) ** 2
        score[np.abs(a) <= 1e-6] = 4
        score[np.abs(b) <= 1e-6] = np.nan
        fields["circular_mse"] = np.nanmean(score, axis=1)
        E = np.abs(proposed) ** 2 / 2
        if name == "duffing":
            E += q**4 / 4
        if name == "pendulum":
            E = v**2 / 2 + 2 * np.sin(q / 2) ** 2
        fields["true_energy_drift"] = drift(E)
    return fields


def recount_bootstrap(stage, scores, report, seeds):
    worst = 0.0
    for claim, (system, _, _, _) in CLAIMS.items():
        strides = [8] * 5 if system == "graph" else [24]
        for tag, summary in report["primary"][claim]["ood"].items():
            values = np.array(differences(scores, seeds, claim, tag))
            rng = np.random.default_rng(70019)
            sampled = rng.integers(len(seeds), size=(4000, len(seeds)))
            slots = []
            offset = 0
            for n in strides:
                slots.append(offset + rng.integers(n, size=(4000, n)))
                offset += n
            groups = np.hstack(slots)
            draws = values[sampled[:, :, None], groups[:, None, :]].mean((1, 2))
            low, high = np.percentile(draws, [2.5, 97.5])
            diff = np.abs(np.array([low, high]) - summary["interval"]).max()
            require(diff < 1e-11, f"{stage} {claim} {tag} interval differs")
            worst = max(worst, float(diff))
    return worst


def sweep(archive, stage, root=ROOT):
    record_dir = root / stage
    training = load(record_dir / "training.json.gz")
    data = load(root / "design" / f"{stage}_test.json.gz")
    scores = load(record_dir / "evaluation/trajectories.json.gz")
    report = load(record_dir / "evaluation/analysis.json")
    seeds = load(Path("configs/geometry.json"))["study"][stage]["seeds"]
    out = {
        "stage": stage,
        "systems": {},
        "interval_max": recount_bootstrap(stage, scores, report, seeds),
    }
    for system, study in scores.items():
        target = archive / f"score-{stage}" / f"{system}.pt"
        require(
            file_digest(target)
            == report["manifest"]["systems"][system]["trajectory_file_sha256"],
            "paths changed",
        )
        bundle = torch.load(target, map_location="cpu", weights_only=True)
        graph = system == "graph"
        truth = {}
        audit = {"counts": {}, "max_disagreement": {}, "refinement_max": 0.0}
        for split in study["groups"]:
            tab = data[split]
            if graph:
                sizes = sorted({len(x["q"]) for x in tab["graph"]})
                groups = {
                    str(n): spring_grid([r for r in tab["graph"] if len(r["q"]) == n])
                    for n in sizes
                }
            else:
                groups = {"path": oscillator_grid(system, tab["oscillator"])}
            for size, (z, law) in groups.items():
                dt, count = (0.04, 80) if graph else (0.1, 192)
                coarse = reference(z, law, dt, count, 8)
                fine = reference(z, law, dt, count, 16)
                change = float(np.abs(coarse - fine).max())
                require(change < 2e-5, "independent grid did not converge")
                audit["refinement_max"] = max(audit["refinement_max"], change)
                truth[split, size] = fine
        expected = {f"{system}_{method}-{s}" for method in study["models"] for s in seeds}
        require(set(bundle) == expected, "missing predicted paths")
        for key, content in bundle.items():
            task = training[key]["meta"]["task"]
            model = task["name"].split("_", 1)[1]
            rows = study["models"][model][str(task["seed"])]
            for tag, diagnostics in rows.items():
                k = task["snapshots"][tag]
                for split, fields in diagnostics.items():
                    arrays = content[f"{k}_{split}"]
                    sizes = sorted(arrays)
                    checks = [errors(system, arrays[n].numpy(), truth[split, n]) for n in sizes]
                    for metric in checks[0]:
                        actual = np.concatenate([v[metric] for v in checks])
                        recorded = np.array(fields[metric], dtype=float)
                        np.testing.assert_allclose(
                            actual,
                            recorded,
                            rtol=2e-6,
                            atol=2e-6,
                            equal_nan=True,
                            err_msg=f"{key} {tag} {metric}",
                        )
                        difference = float(np.nanmax(np.abs(actual - recorded)))
                        audit["counts"][metric] = audit["counts"].get(metric, 0) + len(actual)
                        audit["max_disagreement"][metric] = max(
                            audit["max_disagreement"].get(metric, 0.0), difference
                        )
        out["systems"][system] = audit
        print(system, audit["counts"]["state_rmse"], "rollout errors checked", flush=True)
        del bundle
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=["pilot", "confirm"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = sweep(args.archive, args.stage)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(results, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
