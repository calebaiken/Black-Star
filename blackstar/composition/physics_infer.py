"""Forward maps and diagnostics. Reference trajectories enter only after free prediction."""

import math

import torch

from ..geometry.maps import map_diagnostics
from ..geometry.measure import accuracy, drift, rms, transformations
from ..geometry.particles import angular, kick_drift_kick
from ..geometry.phase import diagnostics
from ..geometry.reference import pack, unpack
from .frequency import action, rotate
from .interactions import exact_force, exact_potential
from .potentials import duffing_force, duffing_potential


def _trajectory(step, initial, length):
    states = [initial]
    for _ in range(length):
        states.append(step(states[-1]))
    path = torch.stack(states, 1)
    if not path.isfinite().all():
        raise ArithmeticError("unresolved nonfinite primary trajectory")
    return path


def numbers(values):
    """Undefined phase diagnostics stay missing and contribute to coverage counts."""
    return {
        key: [v if math.isfinite(v) else None for v in col.tolist()]
        for key, col in values.items()
    }


def clock_map(system, k, h, *, net=None, control=None, slope=None):
    """Return predictor and number of force, rate-network or supplied rotation evaluations."""
    if net is not None:
        if control is not None:
            raise ValueError("choose model or control")
        if system == "duffing":
            return lambda z: net(z, h), 2
        return lambda z: net(z, k, h), 1
    if control in ("rotation", "slope", "stationary") and system != "duffing":
        w = (
            k.sqrt()
            if control == "rotation"
            else torch.full_like(k, slope if control == "slope" else 0)
        )
        return lambda z: rotate(z, w * h), 1
    if control not in ("verlet", "half"):
        raise ValueError("unknown integrator")
    subdivisions = 1 if control == "verlet" else 2
    dt = h / subdivisions
    omega = k.sqrt()

    def step(z):
        q, p = z.chunk(2, -1)
        for _ in range(subdivisions):
            if system == "duffing":
                half = p + dt * duffing_force(q) / 2
                q = q + dt * half
                p = half + dt * duffing_force(q) / 2
            else:
                half = p - dt * omega * q / 2
                q = q + dt * omega * half
                p = half - dt * omega * q / 2
        return torch.cat((q, p), -1)

    return step, 2 * subdivisions


@torch.no_grad()
def clock_rollout(system, start, k, h, steps, **method):
    step, cost = clock_map(system, k, h, **method)
    path = _trajectory(step, start, steps)
    metrics = map_diagnostics(step, start, autonomous_reversible_system=True)
    return path, metrics, cost * steps * len(start)


@torch.no_grad()
def clock_metrics(system, path, target, k, h, excursion, *, net=None, control=None, slope=None):
    out = accuracy(path, target)
    out.update(diagnostics(path, target, h))
    if system == "duffing":
        q, p = path.unbind(-1)
        true = duffing_potential(q) + p.square() / 2
        out["peak_q"] = q.abs().amax(1)
        out["excursion"] = (out["peak_q"] > excursion).double()
        out["peak_energy_error"] = (true - true[:, :1]).abs().amax(1)
        if net is not None:
            out["learned_energy_drift"] = drift(net.energy(path))
            out["force_rmse"] = rms(net.force(q[:, :1]) - duffing_force(q[:, :1]))
            envelope = net.confinement_scale(path[:, 0])
            if envelope is not None:
                out["continuous_bound"] = envelope
                out["above_bound"] = (out["peak_q"] > envelope + 1e-10).double()
    else:
        i = action(path)
        w = k.sqrt()
        true = (w[:, None] * i).squeeze(-1)
        out["action_drift"] = drift(i.squeeze(-1))
        if net is not None:
            rate = net.rate(i[:, 0], k)
            if net.has_energy:
                out["learned_energy_drift"] = drift(
                    net.hamiltonian(i, k[:, None].expand_as(i)).squeeze(-1)
                )
        elif control in ("verlet", "half", "rotation"):
            rate = w
        elif control == "slope":
            rate = torch.full_like(w, slope)
            out["learned_energy_drift"] = drift((slope * i).squeeze(-1))
        elif control == "stationary":
            rate = torch.zeros_like(w)
        else:
            raise ValueError("unknown rate estimator")
        out["rate"] = rate.squeeze(-1)
        out["rate_bias"] = (rate - w).squeeze(-1)
        out["rate_error"] = out["rate_bias"].abs()
    out["true_energy_drift"] = drift(true)
    return out


def _field(net, alpha, law):
    if net is None:
        return lambda q, a: exact_force(q, a, alpha, law)
    return lambda q, a: net(q, a, alpha)


@torch.no_grad()
def graph_rollout(batch, alpha, h, steps, *, net=None, law=None, subdivisions=1):
    if batch.source is not None or (net is not None and law is not None):
        raise ValueError("isolated graph with one predictor required")
    if subdivisions not in (1, 2) or (subdivisions != 1 and net is not None):
        raise ValueError("half-step control requires a known law")
    field = _field(net, alpha, law)

    def step(z):
        q, p = unpack(z)
        for _ in range(subdivisions):
            q, p = kick_drift_kick(
                lambda x: field(x, batch.edges), q, p, batch.mass, h / subdivisions
            )
        return pack(q, p)

    initial = pack(batch.q, batch.p)
    path = _trajectory(step, initial, steps)
    structural = map_diagnostics(step, initial, autonomous_reversible_system=True)
    return path, structural, 2 * subdivisions * steps * len(initial)


@torch.no_grad()
def graph_metrics(batch, alpha, path, target, law, *, net=None, paired=None):
    out = accuracy(path, target)
    if paired is not None and net is not None:
        # Triangle inequality lower bound on mean raw state RMSE at identical inputs.
        out["counterfactual_rmse"] = accuracy(path, paired)["state_rmse"]
        out["ambiguity_bound"] = rms(target[:, 1:] - paired[:, 1:]) / 2
        out["two_law_mean_rmse"] = (out["state_rmse"] + out["counterfactual_rmse"]) / 2
    q, p = unpack(path)
    b, s, n, d = q.shape
    kinetic = (p.square() / batch.mass[:, None]).sum((-2, -1)) / 2
    positions = q.reshape(b * s, n, d)
    edges = batch.edges.repeat_interleave(s, 0)
    context = alpha.repeat_interleave(s, 0)

    def potential(fn):
        terms = [
            fn(x, a, k)
            for x, a, k in zip(
                positions.split(96), edges.split(96), context.split(96), strict=True
            )
        ]
        return torch.cat(terms).view(b, s)

    true = potential(lambda x, a, k: exact_potential(x, a, k, law))
    out["true_energy_drift"] = drift(true + kinetic)
    if net is not None and net.method == "potential":
        out["learned_energy_drift"] = drift(potential(net.potential) + kinetic)
    momentum = p.sum(-2)
    out["momentum_drift"] = (momentum[:, 1:] - momentum[:, :1]).norm(dim=-1).mean(1)
    out["angular_momentum_drift"] = drift(angular(q, p))
    f = batch.force(_field(net, alpha, law))
    out["force_rmse"] = rms(f - exact_force(batch.q, batch.edges, alpha, law))
    out["net_force"] = f.sum(1).norm(dim=-1)
    out["net_torque"] = angular(batch.q, f).abs()
    return out


@torch.no_grad()
def symmetry(batch, alpha, h, net):
    if batch.source is not None:
        raise ValueError("isolated configurations required")
    field = _field(net, alpha, "algebraic")
    base, f = batch.advance(field, h), batch.force(field)
    results = {}
    for label, (g, perm) in transformations(batch.q.size(1)).items():
        moved = batch.transform(g, perm)
        target = base.transform(g, perm)
        actual = moved.advance(field, h)
        force = rms(moved.force(field) - g.vectors(f[:, perm]))
        delta = rms(pack(actual.q - target.q, actual.p - target.p))
        results[label] = numbers(
            {
                "force_absolute": force,
                "force_normalized": force / rms(f).clamp_min(1e-12),
                "map_absolute": delta,
                "map_normalized": delta / rms(pack(base.q, base.p)).clamp_min(1e-12),
            }
        )
    return results
