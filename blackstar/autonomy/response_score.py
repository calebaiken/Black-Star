"""Grouped graph comparisons. Derive a sign label only after all prediction digests close."""

import math

import torch

from ..composition.physics_data import decode_array
from .fields import Episode
from .laws_score import _scores, diagnostics, predict, snapshots
from .rollout import Frozen, forecast

__all__ = ["contrasts", "controls", "diagnostics", "observe", "predict", "snapshots"]


def controls(plan):
    return ["graph_known", *(f"graph_sparse{h}" for h in plan["observations"])]


def distinguish(target, predicted):
    """An exact pair of two laws. Centered vectors are ±half the force difference."""
    if len(target) % 2 or target.shape != predicted.shape or target.ndim < 2:
        raise ValueError("expected matched pairs")

    def halves(x):
        a, b = x.flatten(1).reshape(-1, 2, x[0].numel()).unbind(1)
        return (a + b) / 2, (a - b) / 2

    def ms(x):
        return x.square().mean(1)

    c, f = halves(target)
    d, p = halves(predicted)
    power = ms(f)
    if (power <= 1e-16).any():
        raise ArithmeticError("insufficient probe distinction")
    within, common = ms(f - p), ms(c - d)
    full = ms((target - predicted).reshape(len(f), -1))
    if not torch.allclose(within + common, full, rtol=1e-12, atol=1e-14):
        raise ArithmeticError("force error identity")
    return {
        k: v.repeat_interleave(2)
        for k, v in {
            "within": within,
            "common": common,
            "floor": power,
            "gain": (p * f).mean(1) / power,
            "skill": 1 - within / power,
        }.items()
    }


@torch.no_grad()
def observe(plan, name, snapshot, data, labels, outputs, dev):
    _, kind = name.split("_")
    for panel in plan["graph"]["panels"]:
        ref = labels["graph"][panel]
        episode = Episode.decode(data["graph"][panel], "graph")
        if kind == "known":
            frozen = Frozen(
                episode, plan["graph"], kind, oracle=decode_array(ref["coefficients"])
            )
            record = forecast(frozen, data["length"]["graph"], plan)
        else:
            record = outputs[panel]
        metrics, families, estimates = _scores("graph", kind, episode, ref, record, plan)
        metrics.update(distinguish(decode_array(ref["forces"]), decode_array(record["forces"])))
        if kind in ("snapshot", "sparse1") and torch.count_nonzero(metrics["skill"]):
            raise ArithmeticError("response without a distinguishing observation")
        # The first law in each pair is constant or Gaussian. Its sign at every link
        # is that of column zero or three respectively. The partner agrees at t=0.
        theta = decode_array(ref["coefficients"])
        sign = theta[::2, 0] + theta[::2, 3]
        groups = ref["groups"]
        if (
            ref["twins"] != 2
            or len(theta) % 4
            or len(theta) != len(groups)
            or not (sign[::2] > 0).all()
            or not (sign[1::2] < 0).all()
            or groups != [g for g in groups[::4] for _ in range(4)]
        ):
            raise ValueError("expected one matched pair per sign per group")
        values = {k: v.tolist() for k, v in metrics.items()}
        for i, group in enumerate(groups):
            measurements = {
                k: (v[i] if math.isfinite(v[i]) else None) for k, v in values.items()
            }
            label = "attractive" if sign[i // 2] > 0 else "repulsive"
            entry = {
                "arm": kind,
                "group": group,
                "metrics": measurements,
                "law": ref["names"][i],
                "proxy": estimates[i].tolist(),
                "predicted_class": families[i],
            }
            yield dict(panel="graph_" + panel, **entry)
            yield dict(panel=f"graph_{panel}_{label}", **entry)


def contrasts(plan, stage):
    main = [
        ("weighted", "basis"),
        ("relative", "weighted"),
        ("anchor", "relative"),
        ("trend", "anchor"),
    ]
    extra = [
        ("scaled", "basis"),
        ("relative", "scaled"),
        ("anchor", "snapshot"),
        ("trend", "basis"),
        ("sparse9", "trend"),
        ("sparse9", "sparse1"),
    ]
    for panel in plan["graph"]["panels"]:
        for suffix in ("", "_repulsive", "_attractive"):
            p = "graph_" + panel + suffix
            for a, b in main + extra:
                for metric in ("force_nrmse", "skill", "clipped_nrmse", "gain"):
                    primary = (
                        p == "graph_id_repulsive"
                        and (a, b) in main
                        and metric in ("force_nrmse", "skill")
                    )
                    yield (
                        p,
                        a,
                        b,
                        metric,
                        metric in ("skill", "gain"),
                        "primary" if primary else "diagnostic",
                    )
