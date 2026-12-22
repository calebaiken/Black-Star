"""Score trajectories, frozen representation probes and future targets separately."""

import torch

from ..composition.frequency import action
from ..composition.physics_data import clock_input, decode_array, encode_array
from ..composition.physics_infer import clock_map, clock_metrics
from ..geometry.maps import map_diagnostics
from ..geometry.measure import clock_metrics as geometry_metrics
from . import codes
from .diagnostics import LinearProbes, labels
from .harmonic import context, features, targets, view
from .training import backbone
from .verification import balances, prefixes


def sections(plan, system, rows):
    return {"views": 4, "strata": [r["k"] for r in rows]}


def controls(system):
    return ("rotation", "half", "stationary")


def questions(system):
    more = ["absolute_drift", "circular_mse", "true_energy_drift", "probe_phase_chord"]
    if system in ("flow", "rate"):
        more.append("probe_frequency_mae")
    if system == "rate":
        more.append("rate_error")
    return "state_nrmse", False, more


def stepper(system, z, k, h, model, control):
    if control:
        return clock_map("variable", k, h, control=control)[0]
    if system == "rate":
        return clock_map("variable", k, h, net=model)[0]
    if system == "harmonic":
        return lambda x: model(torch.zeros_like(k), x, h)
    if system == "flow":
        # This one-step map is used for a local decoder audit only.
        return lambda x: model(features(system, x, k), h, 1)[:, 1, :2]
    raise ValueError("unknown clock")


def path(system, z, k, h, length, model, control):
    if system == "flow" and not control:
        decoded = model(features(system, z, k), h, length)
        return torch.cat((z[:, None], decoded[:, 1:, :2]), 1), {
            "reconstruction_rmse": (decoded[:, 0, :2] - z).square().mean(1).sqrt(),
            "stiffness_mae": (decoded[:, 1:, 2] - k).abs().mean(1),
        }
    step = stepper(system, z, k, h, model, control)
    states = [z]
    for _ in range(length):
        states.append(step(states[-1]))
    return torch.stack(states, 1), {}


@torch.no_grad()
def infer(plan, stage, system, rows, model, control):
    spec = plan["systems"][system]
    z, k = clock_input(rows, spec["input"])
    h = plan["clock"]["dt"]
    length = plan["stages"][stage].get("horizon", plan["clock"]["horizon"])
    rollout, extra = path(system, z, k, h, length, backbone(model), control)
    record = {
        "path": encode_array(rollout.numpy()),
        "extra": {a: b.tolist() for a, b in extra.items()},
    }
    if not control:
        record["codes"] = codes.encode(view, model, spec, *context(system, z, k))
    return record


class Grader:
    @torch.no_grad()
    def __init__(self, run, system, model, control):
        self.system, self.model, self.control = system, model, control
        self.spec = run.plan["systems"][system]
        self.h = run.plan["clock"]["dt"]
        if not control:
            train = run.datasets[system][0]
            z, k = train.start, train.k
            self.encoder = view(backbone(model))
            self.probes = LinearProbes(
                self.encoder(features(system, z, k)),
                labels(z, None if system == "harmonic" else k),
            )

    @torch.no_grad()
    def grade(self, rows, reference, raw):
        system, model, control = self.system, self.model, self.control
        z, k = clock_input(rows, self.spec["input"])
        rollout, truth = decode_array(raw["path"]), decode_array(reference)
        step = stepper(system, z, k, self.h, backbone(model), control)
        if system == "rate" or control:
            metrics = clock_metrics(
                "variable", rollout, truth, k, self.h, 3.0, net=backbone(model), control=control
            )
        else:
            metrics = geometry_metrics("harmonic", torch.zeros_like(k), rollout, truth, self.h)
            metrics["true_energy_drift"] *= k[:, 0].sqrt()
        metrics.update(map_diagnostics(step, z, autonomous_reversible_system=True))
        metrics.update(prefixes(rollout, truth))
        metrics.update(
            balances("energy", action(rollout).squeeze(-1) * k.sqrt(), "conservative")
        )
        amp = rollout.norm(dim=-1)
        metrics["amplitude_mae"] = (amp[:, 1:] - truth[:, 1:].norm(dim=-1)).abs().mean(1)
        metrics["peak_radius"] = amp.amax(1)
        metrics["excursion"] = (metrics["peak_radius"] > 3).double()
        metrics.update(
            {a: torch.tensor(v, dtype=torch.double) for a, v in raw["extra"].items()}
        )
        if control:
            return metrics, {}
        current, _ = context(system, z, k)
        future, y = targets(system, truth[:, self.spec["horizons"]], k)
        y0 = z if system == "harmonic" else torch.cat((z, k), 1)
        measured, info = codes.evaluate(
            view, model, self.spec, raw["codes"], current, y0, future, y, views=4
        )
        metrics.update(measured)
        x = decode_array(raw["codes"]["current"])
        metrics.update(self.probes.measure(x, labels(z, None if system == "harmonic" else k)))
        if system != "harmonic":
            eps = 1e-5
            dx = self.encoder(features(system, z, k + eps)) - self.encoder(
                features(system, z, k - eps)
            )
            metrics["stiffness_sensitivity"] = dx.norm(dim=1) / (2 * eps)
        return metrics, info
