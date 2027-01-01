"""Heuristic distance and compact learned action selectors.

Only the *selection* of supplied deterministic skills is learned here.  The
feature vector depends on the current expression, a candidate action and the
goal expression, never on the concrete goal answer text or problem identity.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import torch
from torch import nn

from ..mir import Store
from .rules import RULE_ORDER, Action

ROOT_OPS: tuple[str, ...] = (
    "num",
    "var",
    "add",
    "mul",
    "neg",
    "div",
    "pow",
    "sqrt",
    "log",
    "exp",
    "sin",
    "cos",
)
FEATURE_RULES: tuple[str, ...] = RULE_ORDER + ("macro",)

CONFIG = {
    "hidden": 24,
    "epochs": 260,
    "patience": 35,
    "lr": 3e-3,
    "weight_decay": 1e-4,
    "batch_groups": 8,
    "seed": 7,
}


def _bag(store: Store, nid: int) -> Counter:
    return Counter(store.get(sub).sexp for _, sub in store.walk(nid))


def bag_similarity(store: Store, a: int, b: int) -> float:
    if a == b:
        return 1.0
    ba, bb = _bag(store, a), _bag(store, b)
    total_a = sum(ba.values())
    total_b = sum(bb.values())
    overlap = sum(min(count, bb[key]) for key, count in ba.items())
    return overlap / max(1, total_a + total_b - overlap)


def heuristic_distance(store: Store, state: int, target: int) -> float:
    """Cheap non-admissible goal-distance heuristic used by classical search."""
    if state == target:
        return 0.0
    ns, nt = store.get(state), store.get(target)
    sim = bag_similarity(store, state, target)
    size_term = abs(ns.size - nt.size) / max(1, ns.size, nt.size)
    root_term = 0.0 if ns.op == nt.op else 1.0
    return 0.75 * (1.0 - sim) + 0.15 * size_term + 0.10 * root_term


def _root_one_hot(op: str) -> list[float]:
    return [1.0 if op == name else 0.0 for name in ROOT_OPS]


def feature_names() -> tuple[str, ...]:
    names: list[str] = []
    names += [f"rule:{name}" for name in FEATURE_RULES]
    names += [f"state_root:{op}" for op in ROOT_OPS]
    names += [f"result_root:{op}" for op in ROOT_OPS]
    names += [
        "state_arith_root",
        "macro_len",
        "prim_steps",
        "address_depth",
        "address_root",
        "guard_count",
        "delta_size",
        "delta_depth",
        "result_size_over_target",
        "result_size_over_state",
        "h_state",
        "h_result",
        "delta_h",
        "bag_sim_state",
        "bag_sim_result",
        "delta_bag_sim",
        "result_exact_target",
        "root_matches_target",
        "state_size_over_target",
        "var_required",
        "substitute_rule",
    ]
    return tuple(names)


FEATURE_DIM = len(feature_names())


def action_features(store: Store, state: int, action: Action, target: int) -> list[float]:
    ns, nr, nt = store.get(state), store.get(action.result), store.get(target)
    row: list[float] = []
    slot = "macro" if action.macro is not None else action.rule
    row += [1.0 if slot == name else 0.0 for name in FEATURE_RULES]
    row += _root_one_hot(ns.op)
    row += _root_one_hot(nr.op)
    h_state = heuristic_distance(store, state, target)
    h_result = heuristic_distance(store, action.result, target)
    sim_state = bag_similarity(store, state, target)
    sim_result = bag_similarity(store, action.result, target)
    row += [
        float(ns.op in ("num", "add", "mul")),
        min(1.0, action.primitive_steps / 4.0),
        min(1.0, action.primitive_steps / 4.0),
        min(1.0, len(action.address) / 6.0),
        1.0 if not action.address else 0.0,
        min(1.0, len(action.guards) / 3.0),
        (nr.size - ns.size) / max(1, ns.size),
        (nr.depth - ns.depth) / max(1, ns.depth),
        nr.size / max(1, nt.size),
        nr.size / max(1, ns.size),
        h_state,
        h_result,
        h_result - h_state,
        sim_state,
        sim_result,
        sim_result - sim_state,
        1.0 if action.result == target else 0.0,
        1.0 if nr.op == nt.op else 0.0,
        ns.size / max(1, nt.size),
        1.0 if action.var is not None else 0.0,
        1.0 if action.rule == "substitute" else 0.0,
    ]
    return row


class RankNet(nn.Module):
    """Compact pairwise/listwise action scorer (no action-order input)."""

    def __init__(self, dim: int = FEATURE_DIM, hidden: int = CONFIG["hidden"]) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1, bias=False),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features).squeeze(-1)

    @property
    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())


class LearnedPolicy:
    """Thin inference wrapper around a trained compact ranker."""

    def __init__(self, model: RankNet) -> None:
        self.model = model.eval()

    @torch.no_grad()
    def scores(
        self, store: Store, state: int, actions: list[Action], target: int
    ) -> list[float]:
        if not actions:
            return []
        matrix = torch.tensor(
            [action_features(store, state, action, target) for action in actions],
            dtype=torch.float32,
        )
        return [float(x) for x in self.model(matrix).tolist()]

    def order(self, store: Store, state: int, actions: list[Action], target: int) -> list[int]:
        scores = self.scores(store, state, actions, target)
        return sorted(range(len(actions)), key=lambda i: (-scores[i], i))


@dataclass
class RankExample:
    group: str
    features: list[list[float]]
    label: int


def build_examples(
    store: Store,
    traces: list[dict],
    target_by_task: dict[str, int],
) -> list[RankExample]:
    """Turn teacher traces into action-ranking examples.

    Each trace record is ``{"task_id", "group", "decisions": [{"state",
    "choices", "label"}]}`` where ``choices`` is the ordered candidate action
    list generated at ``state`` and ``label`` is the chosen action index.
    """
    examples: list[RankExample] = []
    for trace in traces:
        target = target_by_task[trace["task_id"]]
        for decision in trace["decisions"]:
            choices: list[Action] = decision["choices"]
            label = int(decision["label"])
            if not choices or not 0 <= label < len(choices):
                continue
            rows = [
                action_features(store, decision["state"], action, target) for action in choices
            ]
            examples.append(RankExample(group=trace["group"], features=rows, label=label))
    return examples


def train_ranknet(
    train_examples: list[RankExample],
    dev_examples: list[RankExample],
    *,
    seed: int = CONFIG["seed"],
    hidden: int = CONFIG["hidden"],
    epochs: int = CONFIG["epochs"],
    patience: int = CONFIG["patience"],
    lr: float = CONFIG["lr"],
    weight_decay: float = CONFIG["weight_decay"],
    verbose: bool = False,
):
    """Train a listwise cross-entropy selector with early stopping on dev."""
    if not train_examples or not dev_examples or epochs < 1:
        raise ValueError("training and dev examples and positive epochs required")
    torch.manual_seed(seed)
    model = RankNet(FEATURE_DIM, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    def accuracy(examples: list[RankExample]) -> float:
        if not examples:
            return float("nan")
        correct = 0
        model.eval()
        with torch.no_grad():
            for ex in examples:
                x = torch.tensor(ex.features, dtype=torch.float32)
                scores = model(x)
                if int(torch.argmax(scores)) == ex.label:
                    correct += 1
        return correct / len(examples)

    best_state = None
    best_acc = -1.0
    best_epoch = 0
    stale = 0
    history: list[dict] = []
    for epoch in range(epochs):
        model.train()
        total = 0.0
        indices = list(range(len(train_examples)))
        generator = torch.Generator().manual_seed(seed + epoch)
        perm = torch.randperm(len(indices), generator=generator).tolist()
        for start in range(0, len(perm), CONFIG["batch_groups"]):
            batch = [train_examples[i] for i in perm[start : start + CONFIG["batch_groups"]]]
            opt.zero_grad()
            losses = []
            for ex in batch:
                x = torch.tensor(ex.features, dtype=torch.float32)
                logits = model(x)
                target = torch.tensor([ex.label], dtype=torch.long)
                losses.append(nn.functional.cross_entropy(logits.unsqueeze(0), target))
            loss = torch.stack(losses).mean()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(batch)
        train_loss = total / max(1, len(train_examples))
        dev_acc = accuracy(dev_examples)
        history.append({"epoch": epoch, "train_loss": train_loss, "dev_rank_acc": dev_acc})
        if dev_acc > best_acc + 1e-9:
            best_acc = dev_acc
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
        if verbose and epoch % 20 == 0:
            print(f"epoch={epoch} loss={train_loss:.4f} dev_acc={dev_acc:.3f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "best_epoch": best_epoch,
        "best_dev_rank_acc": best_acc,
        "epochs_run": len(history),
        "parameter_count": model.parameter_count,
        "history_tail": history[-5:],
    }


__all__ = [
    "CONFIG",
    "FEATURE_DIM",
    "FEATURE_RULES",
    "LearnedPolicy",
    "RankExample",
    "RankNet",
    "action_features",
    "bag_similarity",
    "feature_names",
    "heuristic_distance",
    "train_ranknet",
]
