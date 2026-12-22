"""Free rollout with fixed chart choice. Report invalid steps even for the supplied metric."""

import math

import torch

from ..composition.physics_data import decode_array, encode_array
from ..geometry.connection import gaussian
from ..geometry.measure import accuracy, rms
from ..geometry.riemannian import MetricMechanics
from ..geometry.round import Round
from ..operators import rk4
from .stereo import FIELDS, ambient, exact_metric, intrinsic, lift, local, transition


def snapshots(plan, stage, name):
    return ["last"]


def controls(plan):
    return ["supplied", "exact"]


def _project(x, v, radius):
    length = x.norm(dim=1, keepdim=True)
    normal = x / length.clamp_min(1e-12)
    return radius * normal, v - (v * normal).sum(1, keepdim=True) * normal


def _exact(x, v, radius, h, length):
    sphere = Round(2, radius)
    result = []
    for a, b in zip(x, v, strict=True):
        start = sphere.tangent(a, b)
        path = [sphere.advance(start, i * h) for i in range(length + 1)]
        result.append(torch.stack([torch.cat([p.base, p.vector]) for p in path]))
    return torch.stack(result)


@torch.no_grad()
def rollout(plan, name, model, initial, length, sign):
    radius = plan["radius"]
    h = plan["duration"] / length
    x, v = initial.chunk(2, -1)
    failed = torch.zeros(len(x), dtype=torch.bool)
    if name == "exact":
        return _exact(x, v, radius, h, length), failed
    external = name in ("ambient", "projected")
    z = initial if external else torch.cat(local(x, v, radius, sign), -1)

    def field(state):
        pos, speed = state.chunk(2, -1)
        if external:
            a = model(state)
        else:
            a, g = intrinsic(model, name, pos, speed)
            if g is not None:
                failed.logical_or_(torch.linalg.cond(g) > plan["max_condition"])
            failed.logical_or_(pos.norm(dim=1) > plan["max_coordinates"])
        return torch.cat([speed, a], -1)

    path = [initial]
    for _ in range(length):
        next_state = rk4(field, z, h)
        q, u = next_state.chunk(2, -1)
        failed |= (~next_state.isfinite() | (next_state.abs() > 100)).any(1)
        if not external:
            failed |= q.norm(dim=1) > plan["max_coordinates"]
        if name == "projected":
            failed |= q.norm(dim=1) < 1e-10
            next_state = torch.cat(_project(q, u, radius), -1)
        z = torch.where(failed[:, None], z, next_state)
        path.append(z if external else torch.cat(lift(*z.chunk(2, -1), radius, sign), -1))
    return torch.stack(path, 1), failed


@torch.no_grad()
def _geometry(plan, name, model, q):
    r = plan["radius"]
    if name == "supplied":

        def field(t):
            return exact_metric(t, r)
    else:
        field = model
    mechanics = MetricMechanics(lambda t: field(t[None])[0])
    g = field(q)
    condition = torch.linalg.cond(g)
    scale = (2 * r) ** 2 / (field(q.new_zeros(1, 2))[0].trace() / 2)
    curvature = [
        float(gaussian(mechanics, t)) if c <= plan["max_condition"] else None
        for t, c in zip(q, condition, strict=True)
    ]
    return {
        "g": encode_array(g),
        "scale": float(scale),
        "curvature": curvature,
        "condition": condition.tolist(),
    }


@torch.no_grad()
def predict(plan, name, model, data, development):
    results = {}
    for arm in ["ambient", "projected"] if name == "ambient" else [name]:
        views = results[arm] = {}
        for panel, row in data.items():
            initial = decode_array(row["initial"])
            for sign in (1, -1):
                key = panel if sign == 1 else panel + "_overlap"
                states, failed = rollout(plan, arm, model, initial, row["length"], sign)
                out = views[key] = {"states": encode_array(states), "failed": failed.tolist()}
                if arm != "exact":
                    a, _ = ambient(model, arm, *initial.chunk(2, -1), plan["radius"], sign)
                    out["acceleration"] = encode_array(a)
                if arm in (*FIELDS, "supplied"):
                    q, _ = local(*initial.chunk(2, -1), plan["radius"], sign)
                    out.update(_geometry(plan, arm, model, q))
    return results


def _relative(g, target):
    return torch.linalg.matrix_norm(g - target) / torch.linalg.matrix_norm(target)


def _measure(plan, record, other, truth, sign):
    r = plan["radius"]
    path = decode_array(record["states"])
    failed = torch.tensor(record["failed"])
    other_failed = torch.tensor(other["failed"])
    measures = accuracy(path, truth)
    x, v = path.chunk(2, -1)
    measures.update(
        constraint=(x.norm(dim=-1) / r - 1).abs().amax(1),
        tangent=(x * v).sum(-1).abs().amax(1),
        speed_drift=(v.norm(dim=-1) - v[:, 0].norm(dim=-1)[:, None]).abs().amax(1),
        trajectory_disagreement=torch.where(
            other_failed, torch.nan, rms(path - decode_array(other["states"]))
        ),
    )
    score = torch.where(
        failed, plan["penalty"], measures["state_nrmse"].clamp_max(plan["penalty"])
    )
    result = {k: torch.where(failed, torch.nan, v) for k, v in measures.items()}
    result.update(failed=failed, clipped_nrmse=score)
    pos, vel = truth[:, 0].chunk(2, -1)
    actual = truth[..., :3]
    denominator = r + sign * actual[..., 2]
    result["reference_leaves_chart"] = (
        actual[..., :2].norm(dim=-1) / denominator.clamp_min(1e-12) > plan["max_coordinates"]
    ).any(1)
    if "acceleration" in record:
        a = decode_array(record["acceleration"])
        reference = -pos * vel.square().sum(-1, keepdim=True) / r**2
        result.update(
            acceleration_rmse=rms(a - reference),
            acceleration_disagreement=rms(a - decode_array(other["acceleration"])),
        )
    if "g" in record:
        g = decode_array(record["g"])
        q, _ = local(pos, vel, r, sign)
        jac = transition(q)
        target = exact_metric(q, r)
        # The supplied scalar gauge fixes the trace at the pole, never the shape.
        c = record["scale"]
        k = g.new_tensor([x if x is not None else torch.nan for x in record["curvature"]])
        result.update(
            metric_error=_relative(g, target),
            scaled_metric_error=_relative(c * g, target),
            chart_disagreement=_relative(jac.mT @ decode_array(other["g"]) @ jac, g),
            scale=c * torch.ones_like(k),
            condition=g.new_tensor(record["condition"]),
            curvature_error=(k - 1 / r**2).abs(),
            scaled_curvature_error=(k / c - 1 / r**2).abs(),
        )
    return result


def observe(plan, name, snapshot, data, labels, outputs, dev):
    for arm, views in outputs.items():
        for panel, ref in labels.items():
            truth = decode_array(ref["states"])
            for sign in (1, -1):
                key = panel if sign == 1 else panel + "_overlap"
                other = panel if sign == -1 else panel + "_overlap"
                stats = _measure(plan, views[key], views[other], truth, sign)
                arrays = {k: v.tolist() for k, v in stats.items()}
                for i, group in enumerate(ref["groups"]):
                    yield {
                        "panel": key,
                        "arm": arm,
                        "group": group,
                        "metrics": {
                            m: (v[i] if math.isfinite(v[i]) else None)
                            for m, v in arrays.items()
                        },
                    }


def contrasts(plan, stage):
    for panel in ("id", "fast", "id_overlap", "fast_overlap"):
        for arm, baseline in [
            ("metric", "chart"),
            ("conformal", "metric"),
            ("calibrated", "metric"),
            ("metric", "ambient"),
            ("projected", "ambient"),
            ("metric", "supplied"),
            ("supplied", "exact"),
        ]:
            primary = panel == "id_overlap" and (arm, baseline) in (
                ("conformal", "metric"),
                ("metric", "chart"),
            )
            yield (
                panel,
                arm,
                baseline,
                "clipped_nrmse",
                False,
                "primary" if primary else "diagnostic",
            )
        for arm in ("calibrated", "conformal"):
            for metric in ("metric_error", "scaled_metric_error", "chart_disagreement"):
                primary = arm == "calibrated" and panel == "id" and metric == "metric_error"
                yield (
                    panel,
                    arm,
                    "metric",
                    metric,
                    False,
                    "primary" if primary else "diagnostic",
                )
