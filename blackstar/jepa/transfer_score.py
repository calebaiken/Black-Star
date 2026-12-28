"""Score unseen orbits, topologies and physical exchanges after sealing free rollouts."""

import torch

from ..composition.interactions import exact_potential
from ..composition.physics_data import decode_array, encode_array, graph_input
from ..composition.physics_infer import (
    clock_metrics,
    clock_rollout,
    graph_metrics,
    graph_rollout,
    numbers,
    symmetry,
)
from ..geometry.data import starts
from ..geometry.maps import map_diagnostics
from ..geometry.measure import clock_metrics as geometry_metrics
from ..geometry.particles import angular
from ..geometry.reference import clock_path, unpack
from ..guidance.mechanics import energy, power
from . import codes
from .diagnostics import LinearProbes, labels
from .training import backbone
from .transfer import Edges, clock_context, clock_targets, view
from .verification import balances, prefixes


def sections(plan, system, rows):
    key = "alpha2" if system == "graph" else "k"
    return {"views": plan["systems"][system].get("views", 4), "strata": [r[key] for r in rows]}


def controls(system):
    return ("law", "half") if system == "graph" else ("rk4", "half", "verlet")


def questions(system):
    if system == "graph":
        extra = ["true_energy_drift", "momentum_drift", "angular_momentum_drift"]
    else:
        law = "true_energy_drift" if system == "duffing" else "work_balance_mae"
        extra = ["absolute_drift", "circular_mse", law]
    return "state_nrmse", False, extra


def path(system, t, z, h, length, net, control):
    if control:
        method = "rk4" if control == "half" else control
        substeps = 2 if control == "half" else 1
        result = clock_path(system, t, z, h, length, method, substeps)
        checks = {}
        if system == "duffing":
            checks = map_diagnostics(
                lambda s: clock_path(system, t, s, h, 1, method, substeps)[:, 1],
                z,
                autonomous_reversible_system=True,
            )
        return result, checks
    if system == "duffing":
        return clock_rollout(system, z, torch.ones_like(t), h, length, net=net)[:2]
    states = [z]
    for i in range(length):
        states.append(net(t + i * h, states[-1], h))
    return torch.stack(states, 1), {}


@torch.no_grad()
def infer(plan, stage, system, rows, model, control):
    spec = plan["systems"][system]
    grid = plan["network" if system == "graph" else "clock"]
    length = plan["stages"][stage].get("horizon", grid["horizon"])
    h, net = grid["dt"], backbone(model)
    if system == "graph":
        g, a = graph_input(rows)
        pred, extra, _ = graph_rollout(
            g,
            a,
            h,
            length,
            net=net,
            law="algebraic" if control else None,
            subdivisions=2 if control == "half" else 1,
        )
        if not control:
            features = Edges(g.mass, g.edges, a).context(g.q, g.p)
    else:
        t, z = starts(system, rows, 4)
        pred, extra = path(system, t, z, h, length, net, control)
        if not control:
            features = clock_context(system, t, z)
    raw = {"path": encode_array(pred.numpy()), "extra": numbers(extra)}
    if not control:
        raw["codes"] = codes.encode(view, model, spec, *features)
    return raw


def graph_checks(g, a, states):
    q, p = unpack(states)
    b, s, n, d = q.shape
    potential = exact_potential(
        q.reshape(-1, n, d),
        g.edges.repeat_interleave(s, 0),
        a.repeat_interleave(s, 0),
    ).reshape(b, s)
    kinetic = (p.square() / g.mass[:, None]).sum((-2, -1)) / 2
    return {
        **balances("energy", kinetic + potential, "isolated"),
        **balances("momentum", p.sum(-2), "isolated", tolerance=1e-9),
        **balances("angular_momentum", angular(q, p), "isolated", tolerance=1e-9),
    }


def clock_checks(system, time, states, h):
    e = energy(system, states)
    if system == "duffing":
        return balances("energy", e, "conservative")
    times = (
        time[:, None]
        + h * torch.arange(states.size(1), dtype=time.dtype, device=time.device)[None, :, None]
    )
    values = power(system, times, states)
    work = 0.5 * h * (values[:, :-1] + values[:, 1:])
    return balances("energy", e, system, exchanges=work, tolerance=0.01)


def tensors(items):
    return {
        k: torch.tensor([v if v is not None else torch.nan for v in row], dtype=torch.double)
        for k, row in items.items()
    }


class Grader:
    @torch.no_grad()
    def __init__(self, run, system, model, control):
        self.system, self.model, self.control = system, model, control
        self.spec = run.plan["systems"][system]
        self.h = run.plan["network" if system == "graph" else "clock"]["dt"]
        if not control and system != "graph":
            train = run.datasets[system][0]
            x, _ = clock_context(system, train.time, train.start)
            self.probes = LinearProbes(
                view(backbone(model))(*x), labels(train.start, None, system)
            )

    def graph(self, rows, states, truth, raw):
        g, a = graph_input(rows)
        net = backbone(self.model)
        metrics = graph_metrics(g, a, states, truth, "algebraic", net=net)
        metrics.update(graph_checks(g, a, states))
        metrics["peak_position"] = unpack(states)[0].norm(dim=-1).amax((1, 2))
        if self.control:
            return metrics, {}
        for motion, scores in symmetry(g, a, self.h, net).items():
            metrics.update({f"{motion}_{k}": v for k, v in tensors(scores).items()})
        edges = Edges(g.mass, g.edges, a)
        current, _ = edges.context(g.q, g.p)
        future, y = edges.targets(truth, self.spec["horizons"])
        measured, info = codes.evaluate(
            view, self.model, self.spec, raw["codes"], current, current[0], future, y
        )
        eps = 1e-5
        x = current[0]
        perturb = x.new_tensor([0, eps])
        encoder = view(net)
        dx = encoder(x + perturb) - encoder(x - perturb)
        measured["alpha_sensitivity"] = dx.norm(dim=1) / (2 * eps)
        metrics.update({k: v.view(len(rows), -1).mean(1) for k, v in measured.items()})
        return metrics, info

    def clock(self, rows, states, truth, raw):
        system, h = self.system, self.h
        t, z = starts(system, rows, 4)
        if system == "duffing":
            metrics = clock_metrics(
                system, states, truth, torch.ones_like(t), h, 3.0, net=backbone(self.model)
            )
            y0 = z[:, :1]
        else:
            metrics = geometry_metrics(system, t, states, truth, h)
            baseline = geometry_metrics(system, t, truth, truth, h)
            metrics["reference_work_balance_mae"] = baseline["work_balance_mae"]
            y0 = z
        radius = states.norm(dim=-1)
        metrics["peak_radius"] = radius.amax(1)
        metrics["amplitude_mae"] = (radius[:, 1:] - truth[:, 1:].norm(dim=-1)).abs().mean(1)
        metrics.update(clock_checks(system, t, states, h))
        if self.control:
            return metrics, {}
        current, _ = clock_context(system, t, z)
        future, y = clock_targets(system, t, truth, h, self.spec["horizons"])
        measured, info = codes.evaluate(
            view, self.model, self.spec, raw["codes"], current, y0, future, y, views=4
        )
        metrics.update(measured)
        x = decode_array(raw["codes"]["current"])
        metrics.update(self.probes.measure(x, labels(z, None, system)))
        return metrics, info

    @torch.no_grad()
    def grade(self, rows, reference, raw):
        states, truth = decode_array(raw["path"]), decode_array(reference)
        evaluate = self.graph if self.system == "graph" else self.clock
        metrics, info = evaluate(rows, states, truth, raw)
        metrics.update(prefixes(states, truth))
        metrics.update(tensors(raw["extra"]))
        return metrics, info
