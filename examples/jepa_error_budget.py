"""Exploratory polar decomposition of existing trajectories. No new fits or decisions."""

import argparse
import csv
from pathlib import Path

import numpy as np

from .composition_checks import close, table
from .jepa_atlas import ARMS, ROOT
from .regrade_physics import decode, states
from .repeat_composition import digest, read, require


def partition(path, truth):
    """Contributions sum to *each trajectory's* NRMSE before averaging.

    Use 2(|x||y| - x.y) to avoid inventing a direction at zero amplitude.
    It is the squared chord times the two radii when both are nonzero.
    """
    if path.ndim != 3 or path.shape[-1] != 2 or path.shape[1] < 2 or not len(path):
        raise ValueError("expected a nonempty batch of planar paths")
    nrmse = states(path, truth)["state_nrmse"]
    x, y = path[:, 1:], truth[:, 1:]
    s, r = (np.linalg.norm(v, axis=2) for v in (x, y))
    scale = (r * r).sum(1)
    require(np.all(scale > 1e-18), "no reference scale")
    require(np.all((r[:, 3 * r.shape[1] // 4 :] ** 2).mean(1) > 1e-18), "no late scale")
    radial = ((s - r) ** 2).sum(1) / scale
    chord = 2 * (r * s - (x * y).sum(2))
    # Only remove roundoff at aligned directions.
    directional = chord.clip(min=0).sum(1) / scale
    close(radial + directional, nrmse**2, "squared polar contributions")
    # Allocate e in proportion to each component of e². The directional
    # subtraction avoids ill conditioning for nearly identical paths.
    radial_share = np.divide(radial, nrmse, out=np.zeros_like(nrmse), where=nrmse > 0)
    directional_share = nrmse - radial_share
    require(np.all(directional_share >= -1e-12), "negative directional allocation")
    return {
        "nrmse": nrmse,
        "radial_part": radial_share,
        "direction_part": directional_share,
        "radial_nmse": radial,
        "direction_nmse": directional,
        "rms_radius_ratio": np.sqrt((s * s).sum(1) / scale),
        "last_quarter_rms_radius_ratio": np.sqrt(
            (s[:, 3 * s.shape[1] // 4 :] ** 2).mean(1)
            / (r[:, 3 * r.shape[1] // 4 :] ** 2).mean(1)
        ),
    }


def records(archive, study):
    config = read(Path(f"configs/jepa_{study}.json"))
    folder = ROOT / study
    published = folder / "confirm/evaluation"
    receipt = read(published / "analysis.json")
    labels = read(folder / "design/confirm_reference.json.gz")
    hashes = read(published / "inference.json")
    require(digest(labels) == receipt["reference_sha256"], "reference mismatch")
    require(
        digest({k: v["outputs_sha256"] for k, v in hashes.items()})
        == receipt["outputs_sha256"],
        "manifest mismatch",
    )
    means = {
        (r["system"], r["arm"], int(r["seed"]), r["panel"]): r
        for r in table(published / "per_seed.csv")
        if r["budget"] == "last"
    }
    for system, spec in config["systems"].items():
        if system == "graph":
            continue
        panel = spec["primary"]
        truth = decode(labels[spec["input"]][panel])
        for seed in config["stages"]["confirm"]["seeds"]:
            for arm in ARMS:
                name = f"{system}-{arm}-{seed}"
                raw = read(archive / study / "predictions-confirm" / f"{name}.json.gz")[
                    "outputs"
                ]
                require(digest(raw) == hashes[name]["outputs_sha256"], name)
                path = decode(raw[str(config["training"]["steps"])][panel]["path"])
                row = means[system, arm, seed, panel]
                result = {k: float(v.mean()) for k, v in partition(path, truth).items()}
                close(result["nrmse"], row["state_nrmse"], "original score")
                yield {
                    "code": spec["code"],
                    "system": system,
                    "panel": panel,
                    "seed": seed,
                    "arm": arm,
                    **result,
                    "circular_mse": row["circular_mse"],
                    "winding_resolved": row["winding_resolved"],
                    "outputs_sha256": hashes[name]["outputs_sha256"],
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [r for study in ("harmonic", "transfer") for r in records(args.archive, study)]
    require(len(rows) == 6 * 5 * len(ARMS), "missing comparisons")
    with args.output.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
