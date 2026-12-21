"""Unreduced per-trajectory diagnostics. No accuracy is inferred from a structural check."""

import torch
from torch import Tensor

from ..guidance.mechanics import OPEN, balance, energy
from .actions import Euclidean, rotation
from .data import as_real
from .dynamics import learned_energy
from .graphs import ConservativeGraph, predict
from .maps import map_diagnostics
from .particles import Particles, angular, kick_drift_kick, spring_energy, spring_force
from .phase import diagnostics
from .reference import pack, unpack


def rms(x: Tensor) -> Tensor:
    return x.flatten(1).square().mean(-1).sqrt()


def accuracy(path: Tensor, truth: Tensor):
    if path.shape != truth.shape or path.ndim != 3 or path.size(1) < 2:
        raise ValueError("expected two [batch, time, coordinates] paths")
    if not torch.isfinite(path).all() or not torch.isfinite(truth).all():
        raise FloatingPointError("nonfinite rollout")
    if not torch.allclose(path[:, 0], truth[:, 0], atol=1e-11, rtol=1e-12):
        raise ValueError("reference and candidate starts differ")
    out = {}
    for name, steps in [("one_step", slice(1, 2)), ("state", slice(1, None))]:
        error = rms(path[:, steps] - truth[:, steps])
        out[name + "_rmse"] = error
        out[name + "_nrmse"] = error / rms(truth[:, steps]).clamp_min(1e-12)
    return out


def drift(series: Tensor):
    return (series[:, 1:] - series[:, :1]).abs().mean(1)


@torch.no_grad()
def clock_metrics(system, t, path, truth, h, *, model=None, step=None):
    result = accuracy(path, truth)
    result.update(diagnostics(path, truth, h))
    E = energy(system, path)
    result["true_energy_drift"] = drift(E)
    if system == "harmonic":
        # Departure from the initial circle in phase space.
        result["action_drift"] = drift(path.square().sum(-1) / 2)
    if system == "pendulum":
        invalid = (E[:, 1:] >= 2) | (path[:, 1:, 0].abs() >= torch.pi)
        result["outside_libration"] = invalid.double().mean(1)
        result["left_libration"] = invalid.any(1).double()
    if model is not None:
        latent = learned_energy(model, path)
        if latent is not None:
            result["learned_energy_drift"] = drift(latent)
    if system in OPEN:
        times = (
            t[:, None]
            + torch.arange(path.size(1) - 1, dtype=t.dtype, device=t.device)[None, :, None] * h
        )
        work = balance(system, times, path[:, :-1], path[:, 1:], h)
        result["work_balance_mae"] = work.cumsum(1).abs().mean(1)
        result["work_balance_final"] = work.sum(1).abs()
    elif step is not None:
        result.update(map_diagnostics(step, path[:, 0], autonomous_reversible_system=True))
    return result


@torch.no_grad()
def particle_metrics(batch: Particles, path, truth, *, model=None, step=None):
    if batch.source is not None or batch.boundary != "free":
        raise ValueError("closed-system diagnostics are not applicable")
    result = accuracy(path, truth)
    q, p = unpack(path)
    b, s, n, d = q.shape
    if not torch.equal(batch.q, q[:, 0]) or not torch.equal(batch.p, p[:, 0]):
        raise ValueError("wrong particle initial conditions")
    if not torch.equal(
        batch.edges, (1 - torch.eye(n, dtype=q.dtype, device=q.device)).expand_as(batch.edges)
    ):
        raise ValueError("study metrics require complete unit edges")
    kinetic = (p.square() / batch.mass[:, None]).sum((-2, -1)) / 2
    positions = q.reshape(b * s, n, d)
    true = kinetic + spring_energy(positions).reshape(b, s)
    result["true_energy_drift"] = drift(true)
    momentum = p.sum(-2)
    result["momentum_drift"] = (momentum[:, 1:] - momentum[:, :1]).norm(dim=-1).mean(1)
    result["angular_momentum_drift"] = drift(angular(q, p))
    if model is not None:
        force = predict(model, batch.q)
        result["force_rmse"] = rms(force - spring_force(batch.q))
        result["net_force"] = force.sum(1).norm(dim=-1)
        result["net_torque"] = angular(batch.q, force).abs()
        if isinstance(model, ConservativeGraph):
            # Bound intermediate edge tensors on laptops.
            latent = torch.cat([model.potential(chunk) for chunk in positions.split(128)])
            result["learned_energy_drift"] = drift(kinetic + latent.reshape(b, s))
    if step is not None:
        result.update(map_diagnostics(step, path[:, 0], autonomous_reversible_system=True))
    return result


def particle_map(batch, force, h, substeps=1):
    def advance(state):
        q, p = unpack(state)
        for _ in range(substeps):
            q, p = kick_drift_kick(force, q, p, batch.mass, h / substeps)
        return pack(q, p)

    return advance


def transformations(n):
    """Fixed composite and separate elements for the disjoint consistency panel."""
    eye = Euclidean.identity(2)
    translate = Euclidean(eye.matrix, as_real([1.2, -0.8]))
    rotate = Euclidean(rotation(as_real(0.83)), eye.translation)
    reflect = Euclidean(as_real([[1, 0], [0, -1]]), eye.translation)
    order = torch.arange(n)
    return {
        "translation": (translate, order),
        "rotation": (rotate, order),
        "reflection": (reflect, order),
        "permutation": (eye, order.roll(1)),
        "combined": (translate.compose(rotate).compose(reflect), order.flip(0)),
    }


@torch.no_grad()
def symmetry(batch, model, h):
    """Measure force and full one-step map, including unequal mass, momentum and relabeling."""
    if batch.source is not None:
        raise ValueError("the learned benchmark is isolated")

    def field(q):
        return spring_force(q) if model is None else predict(model, q)

    q, p = kick_drift_kick(field, batch.q, batch.p, batch.mass, h)
    f = field(batch.q)
    out = {}
    for label, (g, perm) in transformations(batch.q.size(1)).items():
        moved = batch.transform(g, perm)
        q1, p1 = kick_drift_kick(field, moved.q, moved.p, moved.mass, h)
        force_error = rms(field(moved.q) - g.vectors(f[:, perm]))
        state_error = rms(pack(q1 - g.points(q[:, perm]), p1 - g.vectors(p[:, perm])))
        out[label] = {
            "force_absolute": force_error,
            "force_normalized": force_error / rms(f).clamp_min(1e-12),
            "map_absolute": state_error,
            "map_normalized": state_error / rms(pack(q, p)).clamp_min(1e-12),
        }
    return out
