"""Trainable COSMOS interfaces. All physical objectives are existing Black Star code."""

import torch

from ..architectures import LatentFlow
from ..composition.frequency import HarmonicRate, action
from ..composition.physics_data import clock_input, decode_array
from ..geometry.dynamics import objective, predict_segment, transition
from .auxiliary import present


def build(system, spec):
    d = spec["dimension"]
    if system == "harmonic":
        return transition("harmonic", "balance", d)
    if system == "flow":
        return LatentFlow(d=3, latent=d, width=16)
    if system == "rate":
        return HarmonicRate("multi", d)
    raise ValueError("unknown harmonic backbone")


def view(model):
    return model.encoder if isinstance(model, LatentFlow) else model.net[:-1]


def features(system, z, k):
    if system == "harmonic":
        return z
    if system == "flow":
        return torch.cat((z, k), -1)
    if system == "rate":
        return torch.cat((action(z), k), -1)
    raise ValueError("unknown harmonic features")


def context(system, z, k):
    return (features(system, z, k),), None


def targets(system, z, k):
    k = k[:, None].expand(-1, z.size(1), 1)
    return (features(system, z, k),), z if system == "harmonic" else torch.cat((z, k), -1)


class Data:
    def __init__(self, system, spec, section, h):
        self.system, self.h = system, h
        self.start, self.k = clock_input(section["inputs"], spec["input"])
        self.states = decode_array(section["states"])
        self.labels = [spec["labels"]] * len(self.start)
        self.horizons = spec["horizons"]
        self.times = self.start.new_tensor(self.horizons) * h

    def base(self, net, idx):
        z, k, truth = self.start[idx], self.k[idx], self.states[idx]
        if self.system == "harmonic":
            time = torch.zeros_like(k)
            states = predict_segment(net, time, z, self.h, 4)
            return objective("harmonic", "balance", time, states, truth, self.h, 0.2)
        if self.system == "flow":
            y = features(self.system, truth[:, :9], k[:, None].expand(-1, 9, 1))
            predicted = net(features(self.system, z, k), self.h, 8)
            return (predicted - y).square().mean()
        return net.loss(z, k, None, None, self.times, truth[:, self.horizons])

    def pair(self, idx, horizons):
        # The context is rebuilt from descriptors. It is never sliced from the target segment.
        start = self.start[idx]
        z = present(start[:, None], 0)
        k = self.k[idx]
        return (
            *context(self.system, z, k),
            *targets(self.system, self.states[idx][:, horizons], k),
        )
