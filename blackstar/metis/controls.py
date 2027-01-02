"""Small non-neural baselines. No extra runtime dependencies."""

from dataclasses import dataclass
from random import Random

import numpy as np
import torch

from .state import ACTIONS, State


@dataclass
class Tree:
    probabilities: np.ndarray
    feature: int = 0
    threshold: float = 0
    children: tuple = ()

    def predict(self, x):
        if not self.children:
            return self.probabilities
        return self.children[int(x[self.feature] > self.threshold)].predict(x)


def grow(x, y, depth=3):
    """Multi-output CART with summed binary Gini reduction and at least four per leaf."""
    node = Tree(y.mean(0))
    if depth == 0 or len(x) < 8:
        return node
    best = 0
    for j, col in enumerate(x.T):
        for cut in np.unique(col)[:-1]:
            left = col <= cut
            n = int(left.sum())
            if min(n, len(y) - n) < 4:
                continue
            change = y[left].mean(0) - y[~left].mean(0)
            gain = n * (len(y) - n) * float(change @ change)
            if gain > best:
                best = gain
                node.feature, node.threshold = j, float(cut)
    if best > 0:
        left = x[:, node.feature] <= node.threshold
        node.children = tuple(grow(x[m], y[m], depth - 1) for m in (left, ~left))
    return node


def control(name: str, state: State, train, tree, rng: Random):
    x = torch.tensor(state.features, dtype=torch.float32)
    names = ACTIONS[state.domain]
    if name == "hand":
        if state.domain == "proof":
            action = "bag" if x[1] < x[0] else "edit"
        else:
            action = "linear" if x[-1] > 0.15 else "sparse"
        return names.index(action)
    if name == "tree":
        return int(tree.predict(x.numpy()).argmax())
    if name == "nearest":
        nearest = (train.x - x).square().sum(-1).argsort(stable=True)[:5]
        return int(train.y[nearest].mean(0).argmax())
    if name == "uniform":
        return rng.randrange(len(names))
    raise ValueError("unknown control")
