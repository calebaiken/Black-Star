"""COSMOS and NOETHER transfers. The primary objective uses the original model unchanged."""

import torch

from ..composition.physics_data import decode_array, graph_input
from ..composition.potentials import PotentialMap
from ..composition.restoring_tasks import Central
from ..geometry.data import starts
from ..geometry.dynamics import objective, predict_segment, transition
from ..geometry.reference import unpack
from ..guidance.models import transition_inputs


def build(system, spec):
    if system == "duffing":
        return PotentialMap("hybrid", spec["dimension"])
    if system in ("damped", "driven"):
        return transition(system, "balance", spec["dimension"])
    if system == "graph" and spec["dimension"] == 19:
        return Central("positive")
    raise ValueError("unknown transfer backbone or width")


def view(model):
    if isinstance(model, PotentialMap):
        return model.potential.net[:-1]
    if isinstance(model, Central):
        return model.embedding[:-1]
    return model.net[:-1]


def clock_context(system, time, z):
    if system == "duffing":
        return (z[..., :1],), z[..., 1:]
    return (transition_inputs(system, time, z),), None


def clock_targets(system, time, truth, h, horizons):
    z = truth[:, horizons]
    times = time[:, None] + h * time.new_tensor(horizons)[None, :, None]
    inputs, _ = clock_context(system, times, z)
    return inputs, z[..., :1] if system == "duffing" else z


class Edges:
    """One active unordered edge per row. Graph order is retained for shuffling and grading."""

    def __init__(self, mass, edges, alpha):
        n = mass.size(1)
        if not torch.equal(edges, edges.transpose(1, 2)) or (edges < 0).any():
            raise ValueError("nonnegative symmetric graph required")
        if (
            (mass <= 0).any()
            or edges.diagonal(dim1=1, dim2=2).any()
            or (torch.triu(edges, 1).count_nonzero((1, 2)) != n - 1).any()
        ):
            raise ValueError("expected positive masses and n-1 undirected edges")
        self.m = mass
        self.batch, self.i, self.j = torch.triu(edges, 1).nonzero(as_tuple=True)
        self.alpha = alpha[self.batch]
        self.weight = edges[self.batch, self.i, self.j, None]

    def delta(self, x):
        return x[self.batch, self.i] - x[self.batch, self.j]

    def features(self, dq):
        # Same two scalar channels as Interaction._messages, without zero-weight pairs.
        s = dq.square().sum(-1, keepdim=True) / 4
        a = self.alpha if s.ndim == 2 else self.alpha[:, None].expand_as(s)
        return torch.cat((s, a), -1)

    def context(self, q, p):
        dq = self.delta(q)
        dv = self.delta(p / self.m)
        inv = self.m.reciprocal()
        pair = inv[self.batch, self.i] + inv[self.batch, self.j]
        c = torch.cat(
            (
                (dq * dv).sum(-1, keepdim=True),
                dv.square().sum(-1, keepdim=True),
                pair,
                self.weight,
            ),
            -1,
        )
        return (self.features(dq),), c

    def targets(self, truth, horizons):
        q, _ = unpack(truth[:, horizons])
        target = self.features(self.delta(q.transpose(1, 2)))
        return (target,), target


class Data:
    def __init__(self, system, spec, section, h):
        self.system, self.h = system, h
        rows = section["inputs"]
        self.states = decode_array(section["states"])
        if system == "graph":
            self.batch, self.alpha = graph_input(rows)
            self.start = self.batch.q
        else:
            self.time, self.start = starts(system, rows, 4)
        if system in ("duffing", "graph"):
            self.force = decode_array(section["force"])
            if self.force.shape != self.start[..., : spec["observed"]].shape:
                raise ValueError("incorrect force labels")
        self.labels = [spec["labels"]] * len(self.start)

    def base(self, net, idx):
        z = self.start[idx]
        if self.system == "graph":
            force = net(z, self.batch.edges[idx], self.alpha[idx])
            return (force - self.force[idx]).square().mean()
        if self.system == "duffing":
            return (net.force(z[:, :1]) - self.force[idx]).square().mean()
        time = self.time[idx]
        states = predict_segment(net, time, z, self.h, 4)
        return objective(self.system, "balance", time, states, self.states[idx], self.h, 0.2)

    def pair(self, idx, horizons):
        if self.system == "graph":
            g = self.batch
            edge = Edges(g.mass[idx], g.edges[idx], self.alpha[idx])
            return (
                *edge.context(g.q[idx], g.p[idx]),
                *edge.targets(self.states[idx], horizons),
            )
        t = self.time[idx]
        return (
            *clock_context(self.system, t, self.start[idx]),
            *clock_targets(self.system, t, self.states[idx], self.h, horizons),
        )
