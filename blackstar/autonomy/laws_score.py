"""Blind field predictions, independent query and trajectory checks, grouped law recovery."""

import math
from collections import Counter

import torch

from ..composition.physics_data import decode_array
from ..geometry.measure import accuracy, drift, rms
from ..geometry.particles import angular
from ..geometry.phase import diagnostics as phase_diagnostics
from ..geometry.records import publish
from ..geometry.reference import unpack
from .fields import DIM, DRIVE, Episode, library
from .identification import identify
from .rollout import Frozen, forecast, true_potential


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return [
        f"{s}_{kind}"
        for s in DIM
        for kind in ("known", *(f"sparse{h}" for h in plan["observations"]))
    ]


@torch.no_grad()
def predict(plan, name, model, data, development):
    system, kind = name.split("_")
    # The privileged integrator runs only in the separate grading stage.
    if kind == "known":
        return {"oracle": "deferred to grading"}
    return {
        panel: forecast(
            Frozen(Episode.decode(inputs, system), plan[system], kind, model),
            data["length"][system],
            plan,
        )
        for panel, inputs in data[system].items()
    }


def twin_floor(target, size):
    """Optimal MSE for identical inputs. Mean the probe forces within each equivalence class."""
    center = target.reshape(-1, size, *target.shape[1:]).mean(1).repeat_interleave(size, 0)
    return rms(target - center).square()


def _balance(v, path, theta, spec):
    speed = path[..., 1]
    t = spec["spacing"] * (spec["window"] - 1) + spec["dt"] * torch.arange(
        speed.size(1), dtype=path.dtype
    )
    power = speed * (-theta[:, 2:3] * speed + theta[:, 3:4] * (t * DRIVE).cos())
    work = (0.5 * spec["dt"] * (power[:, 1:] + power[:, :-1])).cumsum(1)
    total = 0.5 * speed.square() + v
    return (total[:, 1:] - total[:, :1] - work).abs().mean(1)


def _physical(system, episode, record, path, truth, theta, spec):
    measured = accuracy(path, truth)
    nan = path.new_full((len(path),), torch.nan)
    learned = decode_array(record["potential"]) if "potential" in record else None
    if system == "clock":
        measured.update(phase_diagnostics(path, truth, spec["dt"]))
        potential = true_potential(path, None, theta)
        kin = path[..., 1].square() / 2
        open_system = (theta[:, 2:4] != 0).any(-1)
        measured["balance"] = _balance(potential, path, theta, spec)
        measured["work_balance"] = torch.where(open_system, measured["balance"], nan)
        measured["true_energy_drift"] = torch.where(open_system, nan, drift(kin + potential))
        soft = theta[:, 1] < 0
        barrier = (theta[:, 0] / (-theta[:, 1]).clamp_min(1e-12)).sqrt()
        crossed = path[..., 0].abs().amax(-1) >= barrier
        measured["left_soft_well"] = torch.where(soft, crossed.double(), nan)
        if learned is not None:
            coef = (
                decode_array(record["coefficients"])
                if "coefficients" in record
                else torch.zeros_like(theta)
            )
            measured["model_balance"] = _balance(learned, path, coef, spec)
            measured["model_energy_drift"] = torch.where(
                (coef[:, 2:4] != 0).any(-1), nan, drift(kin + learned)
            )
    else:
        q, p = unpack(path)
        open_system = torch.zeros(len(path), dtype=torch.bool)
        kin = (p.square() / (2 * episode.mass[:, None])).sum((-1, -2))
        true = kin + true_potential(q, episode.edges, theta)
        measured["true_energy_drift"] = drift(true)
        if learned is not None:
            measured["model_energy_drift"] = drift(kin + learned)
        momentum = p.sum(-2)
        measured.update(
            momentum=(momentum[:, 1:] - momentum[:, :1]).norm(dim=-1).amax(1),
            angular_momentum=(angular(q, p) - angular(q[:, :1], p[:, :1])).abs().amax(1),
            equivariance=decode_array(record["equivariance"]),
            absolute_equivariance=decode_array(record["absolute"]),
        )
    measured["conditional_symplectic_defect"] = torch.where(
        open_system, nan, decode_array(record["jacobian"])
    )
    return measured


def _scores(system, kind, episode, ref, record, plan):
    theta = decode_array(ref["coefficients"])
    path, truth = decode_array(record["states"]), decode_array(ref["states"])
    truth_force, force = decode_array(ref["forces"]), decode_array(record["forces"])
    failed = torch.tensor(record["failed"])
    out = _physical(system, episode, record, path, truth, theta, plan[system])
    penalty = plan["cap"]
    clipped = torch.where(failed, penalty, out["state_nrmse"].clamp_max(penalty))
    for k in list(out):
        if k not in ("conditional_symplectic_defect", "equivariance", "absolute_equivariance"):
            out[k] = torch.where(failed, torch.nan, out[k])
    force_error = rms(force - truth_force)
    out.update(
        force_rmse=force_error,
        force_nrmse=force_error / rms(truth_force).clamp_min(1e-12),
        force_mse=force_error.square(),
        initial_mse_bound=twin_floor(truth_force, ref["twins"]),
        failed=failed,
        clipped_nrmse=clipped,
    )
    # Classify the predicted field by fitting its outputs to the supplied supports.
    # A nearest-support label is descriptive. It cannot certify an unknown law.
    projection = identify(system, library(episode.probes, episode.edges), force)
    projected = projection.coefficients
    proxy = decode_array(record["coefficients"]) if "coefficients" in record else projected
    error = proxy - theta[:, : DIM[system]]
    known = (theta[:, DIM[system] :] == 0).all(1)
    category = record.get("estimate", projection.family)
    label_hit = torch.tensor([a == b for a, b in zip(ref["names"], category, strict=True)])
    out["projection_misfit"] = projection.residual
    out["class_accuracy"] = torch.where(known, label_hit.double(), torch.nan)
    out["coefficient_rmse"] = torch.where(known, rms(error), torch.nan)
    for j in range(DIM[system]):
        out[f"coefficient_{j}_mae"] = torch.where(known, error[:, j].abs(), torch.nan)
    if kind.startswith("sparse"):
        accepted = torch.tensor(record["compatible"])
        corroborated = (
            accepted
            & known
            & label_hit
            & (error.abs().amax(1) < 1e-6)
            & (out["force_nrmse"] < 1e-6)
            & (clipped < 0.05)
        )
        out.update(
            rank=torch.tensor(record["rank"]),
            conditioning=torch.tensor(record["gap"], dtype=torch.float64),
            history_residual=torch.tensor(record["residual"], dtype=torch.float64),
            compatible=accepted,
            unresolved=~accepted,
            corroborated=corroborated,
            false_compatibility=accepted & (~known | ~label_hit),
        )
    return out, category, proxy


@torch.no_grad()
def observe(plan, name, snapshot, data, labels, outputs, dev):
    system, kind = name.split("_")
    for panel in plan[system]["panels"]:
        inputs, ref = data[system][panel], labels[system][panel]
        episode = Episode.decode(inputs, system)
        if kind == "known":
            theta = decode_array(ref["coefficients"])
            record = forecast(
                Frozen(episode, plan[system], kind, oracle=theta), data["length"][system], plan
            )
        else:
            record = outputs[panel]
        results, names, proxy = _scores(system, kind, episode, ref, record, plan)
        arrays = {k: v.tolist() for k, v in results.items()}
        for i, group in enumerate(ref["groups"]):
            metrics = {k: (v[i] if math.isfinite(v[i]) else None) for k, v in arrays.items()}
            row = {
                "arm": kind,
                "group": group,
                "metrics": metrics,
                "proxy": proxy[i].tolist(),
                "predicted_class": names[i],
                "law": ref["names"][i],
            }
            yield {**row, "panel": f"{system}_{panel}"}
            if panel == "id":
                yield {**row, "panel": f"{system}_id_{ref['names'][i]}"}


def contrasts(plan, stage):
    for system in DIM:
        primary = [
            ("basis", "initial"),
            ("sparse9", "sparse1"),
            ("basis", "direct"),
            ("sparse9", "basis"),
        ]
        if system == "graph":
            primary += [("equivariant", "direct"), ("potential", "direct")]
        extra = [
            ("hybrid", "basis"),
            ("potential", "basis"),
            ("sparse9", "sparse4"),
            ("sparse4", "sparse2"),
            ("sparse9", "known"),
        ]
        for panel in plan[system]["panels"]:
            p = f"{system}_{panel}"
            for left, right in primary + extra:
                for metric in ("force_nrmse", "clipped_nrmse"):
                    priority = (
                        "primary"
                        if panel == "id" and (left, right) in primary
                        else "diagnostic"
                    )
                    yield p, left, right, metric, False, priority
            if panel != "novel":
                for metric, higher in (("class_accuracy", True), ("coefficient_rmse", False)):
                    for left, right in primary:
                        yield p, left, right, metric, higher, "diagnostic"
            yield p, "sparse9", "sparse1", "corroborated", True, "diagnostic"


def diagnostics(rows, output):
    counts = Counter()
    for row in rows:
        if row["panel"].count("_") == 1:
            counts[row["panel"], row["arm"], row["law"], row["predicted_class"]] += 1
    publish(
        output / "class_counts.json.gz",
        [[p, a, target, guess, n] for (p, a, target, guess), n in sorted(counts.items())],
    )
    first, spectra, accepted = [], [], 0
    for row in rows:
        if row["panel"].count("_") != 1:
            continue
        m = row["metrics"]
        if row["arm"] in ("initial", "sparse1"):
            first.append(m["force_mse"] - m["initial_mse_bound"])
        if row["arm"] == "sparse9":
            spectra.append(
                [
                    row["panel"],
                    row["group"],
                    row["law"],
                    row["proxy"],
                    m["rank"],
                    m["conditioning"],
                    m["history_residual"],
                    m["compatible"],
                    m["corroborated"],
                ]
            )
        accepted += int(m.get("false_compatibility", False))
    publish(output / "estimates.json.gz", spectra)
    return {
        "sparse_false_compatibilities": accepted,
        "sparse9_estimates": len(spectra),
        "initial_observations": len(first),
    }
