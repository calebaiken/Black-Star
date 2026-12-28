"""NOETHER. Six force predictors, none given a numerical spring coefficient."""

import torch
from torch import Tensor, nn

from ..architectures import MessageGraph
from ..mechanics import PairwiseForce, gradient, smooth_mlp
from .particles import complete, graph_inputs, separation

GRAPH_METHODS = ("mlp", "augmented", "message", "pairwise", "equivariant", "potential")


class _InvariantEdges(nn.Module):
    """Directed scalar weights from squared distances and node neighborhood summaries."""

    def __init__(self, width: int = 24, channels: int = 6):
        super().__init__()
        self.embedding = smooth_mlp(1, channels, width)
        self.readout = smooth_mlp(1 + 2 * channels, 1, width)

    def messages(self, q: Tensor, edges: Tensor | None):
        a = graph_inputs(q, edges).unsqueeze(-1)
        delta, r2 = separation(q)
        distance = r2 / 4
        local = (self.embedding(distance) * a).sum(2) / (q.size(1) - 1)
        sender = local.unsqueeze(2).expand(-1, -1, q.size(1), -1)
        inputs = torch.cat([distance, sender, sender.transpose(1, 2)], -1)
        return delta, r2, a * self.readout(inputs)


class EquivariantGraph(_InvariantEdges):
    """Directed E(d)-equivariant vector update. Equal and opposite pairs are not imposed."""

    def forward(self, q: Tensor, edges: Tensor | None = None) -> Tensor:
        delta, _, weights = self.messages(q, edges)
        return (delta * weights).sum(2)


class ConservativeGraph(_InvariantEdges):
    """Differentiate the entire invariant scalar, including its neighborhood features."""

    def potential(self, q: Tensor, edges: Tensor | None = None) -> Tensor:
        _, r2, weights = self.messages(q, edges)
        return (weights * r2).sum((1, 2, 3)) / 2

    def forward(self, q: Tensor, edges: Tensor | None = None) -> Tensor:
        if torch.is_inference_mode_enabled():
            raise ValueError("force gradients require no_grad or normal autograd mode")
        return -gradient(lambda x: self.potential(x, edges), q)


class PackedMLP(nn.Module):
    """An order-sensitive planar MLP with occupied slots and padding through eight nodes."""

    def __init__(self, width=40):
        super().__init__()
        self.net = smooth_mlp(24, 16, width)

    def forward(self, q):
        b, n, d = q.shape
        if d != 2 or not 2 <= n <= 8:
            raise ValueError("padded baseline expects 2..8 planar positions")
        features = torch.cat((q, torch.ones_like(q[..., :1])), -1)
        padded = torch.nn.functional.pad(features, (0, 0, 0, 8 - n))
        return self.net(padded.flatten(1)).reshape(b, 8, 2)[:, :n]


def build_graph(method: str) -> nn.Module:
    if method in ("mlp", "augmented"):
        return PackedMLP()
    if method == "message":
        return MessageGraph(2, 20, 2)
    if method == "pairwise":
        return PairwiseForce(40)
    if method == "equivariant":
        return EquivariantGraph()
    if method == "potential":
        return ConservativeGraph()
    raise ValueError("unknown graph architecture")


def predict(model: nn.Module, q: Tensor) -> Tensor:
    """Common comparison support is the complete, unit-weight graph."""
    if isinstance(model, MessageGraph):
        return model(q, complete(q))
    return model(q)
