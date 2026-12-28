"""Recount motivating PR #6 results from raw predictions without importing Black Star.

The original archived outputs or a strict replay are required. Only published
prediction and input digests are trusted. The model, scorer and saved metrics
are not used to reconstruct the numbers below.
"""

import argparse
import base64
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

BASE = Path("results/composition")


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix == ".gz" else raw)


def checked(data, digest):
    if (
        hashlib.sha256(
            json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        ).hexdigest()
        != digest
    ):
        raise ValueError("PR #6 content digest mismatch")
    return data


def test_data(study):
    design = BASE / study / "design"
    return checked(
        read(design / "confirm_test.json.gz"),
        read(design / "index.json")["records"]["confirm_test"],
    )


def outputs(archive, study, job):
    entry = read(BASE / study / "confirm/evaluation/inference.json")[str(job)]
    raw = read(archive / study / f"predictions-confirm/{job}.json.gz")
    return checked(raw["outputs"], entry["outputs_sha256"])


def array(block):
    return np.frombuffer(base64.b64decode(block["f64"], validate=True), "<f8").reshape(
        block["shape"]
    )


def recount(archive):
    algebra = test_data("algebra")["algebra"]
    rows = algebra["compose"]
    index = sum(len(algebra[k]) for k in algebra if k != "compose") * 3
    hits = {"correct_fields": 0, "missed_shift": 0, "correct_product": 0, "trials": 0}
    for seed in range(311, 316):
        records = outputs(archive, "algebra", seed)["readers"]["last"]["tree_shuffle"]
        for i, r in enumerate(rows):
            s = records[index + 3 * i]
            expected = {
                "coefficient": r["a"],
                "degree": str(r["n"]),
                "offset": str(r["b"]),
                "variable": r["views"][0]["name"],
            }
            hits["correct_fields"] += expected == s["fields"]
            hits["missed_shift"] += s["shift"] == 0
            hits["correct_product"] += s["product"] == 1
            hits["trials"] += 1
    combo = test_data("locality")["combo"]
    locality = {}
    for arm in ("global", "focus", "subtree"):
        locality[arm] = [
            sum(
                all(p[k] == t[k] for k in ("fields", "product", "shift"))
                for p, t in zip(
                    outputs(archive, "locality", f"{arm}-{seed}")["combo"], combo, strict=True
                )
            )
            / len(combo)
            for seed in range(711, 716)
        ]
    physics = test_data("physics")
    duffing = array(physics["duffing"]["scale"]["targets"]["states"])[:, 1:]
    physics_metrics = {}
    for name in ("unit_energy", "force_bounded", "force_hybrid", "force_polynomial"):
        values = []
        for seed in range(411, 416):
            block = outputs(archive, "physics", f"{name}-{seed}")["variants"]["300"]["panels"][
                "scale"
            ]
            path = array(block["paths"][0])
            if name == "unit_energy":
                # Compare successive principal angles directly to the exact increment h.
                u = path[:, :, 0] - 1j * path[:, :, 1]
                increments = np.angle(u[:, 1:] / u[:, :-1])
                if not np.all(np.abs(increments) < np.pi / 2):
                    raise ValueError("unresolved winding")
                error = np.abs((increments - 0.1).sum(axis=1))
            else:
                error = np.linalg.norm(path[:, 1:] - duffing, axis=(1, 2)) / np.linalg.norm(
                    duffing, axis=(1, 2)
                )
            values.append(float(error.mean()))
        physics_metrics[name] = {"per_seed": values, "mean": float(np.mean(values))}
    proof = {}
    for job in ["outer", "inner", "compact", *range(611, 616)]:
        traces = outputs(archive, "proof", job)
        if len(traces) != 60 or any(t["calls"] > 12 or t["nodes"] > 9 for t in traces):
            raise ValueError("wrong proof budget")
        proof[str(job)] = sum(t["outcome"] == "VERIFIED" for t in traces)
    return {
        "source": "7aefd982e76810c376974347f34254e2fd495bd7",
        "stage": "confirm",
        "tree_composition": hits,
        "locality_combo_joint": locality,
        "larger_amplitudes": physics_metrics,
        "units": {
            "unit_energy": "absolute cumulative phase error in radians",
            "force_*": "trajectory state NRMSE",
        },
        "proof_successes_out_of_60": proof,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(json.dumps(recount(parser.parse_args().archive), indent=2, allow_nan=False))
