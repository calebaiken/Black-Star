"""Post-fit, fixed-control attribution of great-circle predictions to projection alone."""

import argparse
from pathlib import Path

import numpy as np
import torch

from blackstar.autonomy.evidence import collapse, report
from blackstar.autonomy.metrics_score import _project
from blackstar.geometry.measure import accuracy
from blackstar.geometry.records import publish, read, require_hash
from examples.audit_autonomy_groups import PUBLIC, locked, tensor
from examples.repeat_composition import require


def project_path(initial, radius, duration, count, keep):
    q, v = initial.chunk(2, 1)
    speed = v.norm(dim=1, keepdim=True)
    states = [initial]
    for _ in range(count):
        q, v = _project(q + (duration / count) * v, v, radius)
        if keep:
            v = v * speed / v.norm(dim=1, keepdim=True).clamp_min(1e-14)
        states.append(torch.cat([q, v], 1))
    return torch.stack(states, 1)


def scalar(initial, radius, duration, count, keep):
    """Independent NumPy recurrence using speed and accumulated angle only."""
    q, v = np.split(initial, 2, axis=1)
    v0 = np.linalg.norm(v, axis=-1, keepdims=True)
    axis = v / np.maximum(v0, 1e-14)
    t = duration / count
    index = np.arange(count + 1)[None, :]
    rate = v0 / np.sqrt(1 + index * (v0 * t / radius) ** 2 * (not keep))
    angle = np.arctan(t * rate[:, :-1] / radius).cumsum(axis=1)
    angle = np.pad(angle, ((0, 0), (1, 0)))[:, :, None]
    w = np.exp(1j * angle) * (q / radius - 1j * axis)[:, None, :]
    return np.concatenate([radius * w.real, -rate[..., None] * w.imag], -1)


def predictions(work, plan, stage):
    home = PUBLIC / "metrics" / stage / "review"
    ledger = read(home / "inference.json.gz")
    require_hash(
        {k: v["outputs_sha256"] for k, v in ledger.items()},
        read(home / "analysis.json")["outputs_sha256"],
        "inference",
    )
    rows = locked(work, "metrics", stage, "test")
    for seed in plan["stages"][stage]["seeds"]:
        job = f"ambient-{seed}-last"
        record = read(work / "metrics" / stage / "predictions" / (job + ".json.gz"))["outputs"]
        require_hash(record, ledger[job]["outputs_sha256"], job)
        for panel in rows:
            result = record["projected"][panel]
            require(
                result == record["projected"][panel + "_overlap"] and not any(result["failed"]),
                "unpaired projections",
            )
            yield panel, "projected", seed, tensor(result["states"]), 0.0
    r, duration, count = plan["radius"], plan["duration"], plan["steps"]
    for panel, data in rows.items():
        initial = tensor(data["initial"])
        q, v = np.split(initial, 2, axis=1)
        t = np.linspace(0.0, duration, count + 1)[None, :, None]
        y = np.concatenate(
            [q[:, None] + t * v[:, None], np.broadcast_to(v[:, None], (len(v), count + 1, 3))],
            -1,
        )
        yield panel, "free", 0, y, 0.0
        for factor in (1, 2, 4):
            n = count * factor
            for keep, name in ((False, "project"), (True, "speed")):
                series = project_path(torch.tensor(initial), r, duration, n, keep).numpy()
                gap = float(abs(scalar(initial, r, duration, n, keep) - series).max())
                require(gap < 1e-11, "great-circle projection formula")
                yield panel, name + str(n), 0, series[:, ::factor], gap


def review(work, dest):
    torch.set_num_threads(1)
    plan = read(Path("configs/autonomy_metrics.json"))
    require_hash(
        plan, read(PUBLIC / "metrics/design/index.json")["config_sha256"], "configuration"
    )
    dest.mkdir(parents=True, exist_ok=False)
    for stage in ("pilot", "confirm"):
        predictions_first = list(predictions(work, plan, stage))
        labels = locked(work, "metrics", stage, "reference")
        observations = []
        gaps, arms = [], set()
        for panel, name, seed, path, gap in predictions_first:
            gaps.append(gap)
            if not seed:
                arms.add(name)
            batch = torch.tensor(path)
            measures = accuracy(batch, torch.tensor(tensor(labels[panel]["states"])))
            v = batch[:, :, 3:].norm(dim=-1)
            measures["speed_loss"] = v[:, 0] - v[:, -1]
            for i, g in enumerate(labels[panel]["groups"]):
                observations.append(
                    {
                        "arm": name,
                        "panel": panel,
                        "seed": seed,
                        "group": g,
                        "metrics": {k: float(row[i]) for k, row in measures.items()},
                    }
                )
        contrasts = [
            (panel, "projected", arm, "state_nrmse", False, "exploratory")
            for panel in sorted(labels)
            for arm in sorted(arms)
        ]
        root = dest / stage
        root.mkdir()
        info = report(root, collapse(observations), plan, stage, contrasts)
        audit = {**info, "max_scalar_gap": max(gaps), "observations": len(observations)}
        publish(root / "audit.json", audit)
        print(stage, audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    review(args.first, args.output)
