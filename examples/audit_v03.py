"""Recheck the five frozen v0.3 records. Requires the research extra for DOP853."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import torch

from blackstar.academy import problems
from blackstar.benchmarks import CLASSICAL, reference
from blackstar.language import restore
from blackstar.training import fingerprint
from blackstar.transfer import audit, partitions
from examples.summarize import summary


def read(path):
    return Path(path).read_text(encoding="utf-8")


def rerun(root):
    """Use separate processes, identical command-line defaults, and a new directory."""
    root.mkdir(exist_ok=False, parents=True)
    for config, folder in [
        ("transfer", "transfer"),
        ("nano", "nano-paired"),
        ("auxiliary", "auxiliary"),
    ]:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "blackstar",
                "train",
                f"configs/{config}.json",
                root / folder,
            ],
            check=True,
        )
    for name in ("models", "constraints"):
        with (root / f"{name}.json").open("x") as out:
            subprocess.run([sys.executable, "-m", "examples." + name], check=True, stdout=out)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "blackstar",
            "benchmark",
            "all",
            "--output",
            root / "physics.json",
        ],
        check=True,
    )


def independent_rhs(name):
    """Independent NumPy implementations. Angles in radians and unit masses."""
    import numpy as np

    def rhs(t, y):
        if name == "double":
            q, r, u, v = y
            # Solve M a = Q instead of eliminating one acceleration by hand.
            c = np.cos(q - r)
            b = [-2 * np.sin(q) - v * v * np.sin(q - r), -np.sin(r) + u * u * np.sin(q - r)]
            return [u, v, *np.linalg.solve([[2, c], [c, 1]], b)]
        if name == "gravity":
            return [*y[2:], *(-y[:2] / np.linalg.norm(y[:2]) ** 3)]
        q, v = y
        return [
            v,
            {
                "harmonic": -q,
                "driven": 0.3 * np.cos(2 * t) - q,
                "damped": -q - v / 5,
                "duffing": -q * (1 + q * q),
                "pendulum": -np.sin(q),
            }[name],
        ]

    return rhs


def independent_mechanics():
    import numpy as np
    from scipy.integrate import solve_ivp

    a = torch.cat(
        [
            torch.linspace(lo, hi, n, dtype=torch.double)
            for lo, hi, n in [(0.2, 0.9, 24), (0.23, 0.87, 8), (1.05, 1.35, 8)]
        ]
    )
    times = np.linspace(0, 3.2, 33)
    results = {}
    for name in CLASSICAL:
        truth = reference(name, a).numpy()
        changes = []
        errors = []
        for i, p in enumerate(a.tolist()):
            start = {
                "gravity": [1 + p, 0, 0, 1 / (1 + p) ** 0.5],
                "double": [p, p / 2, 0, 0],
            }.get(name, [p, 0])
            paths = []
            for tol in (1e-10, 1e-12):
                sol = solve_ivp(
                    independent_rhs(name),
                    (0, 3.2),
                    start,
                    t_eval=times,
                    method="DOP853",
                    rtol=tol,
                    atol=tol / 100,
                )
                if not sol.success or len(sol.t) != 33:
                    raise ArithmeticError(sol.message)
                paths.append(sol.y.T)
            changes.append(abs(paths[0] - paths[1]).max())
            errors.append(abs(paths[1] - truth[i]).max())
        results[name] = {
            "max_change": float(max(changes)),
            "max_difference": float(max(errors)),
        }
        if max(errors) > 1e-6 or max(changes) > 1e-7:
            raise ArithmeticError(results[name])
    return results


def historical_record(name):
    return json.loads(read(f"results/{name}.json"))


def compare(root):
    """Ignore wall times, paths and serialized optimizer byte hashes only."""
    rows = partitions()
    regenerated = summary(root)
    old = historical_record("transfer")
    loaded = 0
    for key, item in regenerated["runs"].items():
        ckpt = Path(item["checkpoint"])
        for file in ("last.pt", "best.pt"):
            model, meta = restore(ckpt / file)
            assert sum(p.numel() for p in model.parameters()) == item["parameters"]
            assert meta["settings"]["steps"] == 300 and meta["settings"]["batch"] == 16
            assert meta["settings"]["seed"] == int(key.rsplit("-", 1)[1])
            loaded += 1
    for data in (regenerated, old):
        for run in data["runs"].values():
            for key in ("checkpoint", "last_sha256", "tokens_per_second", "seconds"):
                del run[key]
    matched = {
        "partitions": {"sha256": fingerprint(rows), "splits": audit(rows)}
        == historical_record("partitions"),
        "transfer": regenerated == old,
    }
    for name, field in (("models", "results"), ("constraints", None), ("physics", "systems")):
        actual = json.loads(read(root / f"{name}.json"))
        expected = historical_record(name)
        if field:
            for item in [actual, expected]:
                for record in item[field].values():
                    del record["seconds"]
        matched[name] = actual == expected
    legacy = problems()
    trained = {r.answer for r in legacy if r.split == "train"}
    tested = {r.answer for r in legacy if r.split == "test"}
    assert len(tested) == len(tested & trained) == 78
    return {
        "base": "25f59765c1438da5c7d8ab6a025ea75d6e785f54",
        "matched": matched,
        "reloaded": loaded,
        "v02_distinct_holdout_answers_also_in_training": len(tested & trained),
        "archived_file_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path("results").glob("*.json"))
            if p.stem in matched
        },
        "DOP853_40_starts_33_times": independent_mechanics(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()
    if args.rerun:
        rerun(args.root)
    torch.set_num_threads(1)
    result = compare(args.root)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(result["matched"].values()):
        raise SystemExit("mismatch with archived study")
