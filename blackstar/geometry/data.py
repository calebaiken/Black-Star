"""Deterministic training labels from the frozen, integer-valued design descriptors."""

import math

import torch
from torch import Tensor

from ..guidance.mechanics import classical, initial
from .actions import Euclidean, rotation
from .design import SCALE
from .particles import Particles, complete, spring_force

DTYPE = torch.float64


def as_real(values):
    return torch.tensor(values, dtype=DTYPE)


def particles(rows: list[dict]) -> Particles:
    q = as_real([row["q"] for row in rows]) / SCALE
    p = as_real([row["p"] for row in rows]) / SCALE
    mass = as_real([row["mass"] for row in rows]).unsqueeze(-1) / SCALE
    return Particles(q, p, mass, complete(q))


def by_size(rows: list[dict]):
    sizes = sorted({len(row["q"]) for row in rows})
    groups = {}
    offset = 0
    for n in sizes:
        selected = [row for row in rows if len(row["q"]) == n]
        if rows[offset : offset + len(selected)] != selected:
            raise ValueError("graph rows must be grouped by size")
        groups[n] = (offset, particles(selected))
        offset += len(selected)
    return groups


def graph_labels(rows: list[dict]):
    return {
        n: (offset, x.q, spring_force(x.q, x.edges)) for n, (offset, x) in by_size(rows).items()
    }


def augment(q: Tensor, f: Tensor, move: dict) -> tuple[Tensor, Tensor]:
    rot = rotation(as_real(move["turn"] * math.tau / 10**6))
    if move["reflect"]:
        rot[0].neg_()
    action = Euclidean(rot, as_real(move["shift"]) / SCALE)
    order = move["perm"]
    if sorted(order) != list(range(q.size(1))):
        raise ValueError("bad augmentation permutation")
    return action.points(q[:, order]), action.vectors(f[:, order])


def starts(system: str, rows: list[dict], phases: int) -> tuple[Tensor, Tensor]:
    group = as_real([[row[k] for k in ("radius", "phase", "drive")] for row in rows])
    radius, offset, drive = group.repeat_interleave(phases, dim=0).unbind(1)
    index = torch.arange(phases, dtype=DTYPE).repeat(len(rows))
    angle = math.tau * (offset / 10**6 + index / phases)
    t = (
        math.pi * drive[:, None] / 10**6
        if system == "driven"
        else torch.zeros_like(drive[:, None])
    )
    return t, initial(system, radius / SCALE, angle)


def clock_labels(system: str, rows: list[dict], settings: dict):
    """Four supervised successors. Exact rotations or eight refined RK4 steps per target."""
    t, z = starts(system, rows, settings["phases"])
    h, length = settings["dt"], settings["segment"]
    if system == "harmonic":
        a = torch.arange(length + 1, dtype=DTYPE)[None, :, None] * h
        tangent = torch.stack([z[:, 1], -z[:, 0]], -1)
        return t, z[:, None] * a.cos() + tangent[:, None] * a.sin()
    path = [z]
    for i in range(length):
        for j in range(8):
            z = classical(system, "rk4", t + h * (i + j / 8), z, h / 8)
        path.append(z)
    return t, torch.stack(path, 1)
