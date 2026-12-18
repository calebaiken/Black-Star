"""Paired finite-population schedules with exactly matched row counts."""

import random
from collections import Counter

from ..training import Settings

SMALL = (
    "mixed",
    "progressive",
    "replay",
    "adaptive",
    "derivation",
    "intermediate",
    "filtered",
    "noisy",
    "derivation_matched",
    "intermediate_matched",
    "answer_mask",
)
NANO = ("A_baseline", "B_rotary", "C_scalar", "D_extract")
LEVELS = (1, 2, 3)


def allocation(method, block, prior, losses, rng):
    if not 0 <= block < 12:
        raise ValueError("expected one of twelve blocks")
    if method == "progressive":
        return [1 + block // 4] * 9
    if method == "replay":
        if block < 3:
            return [1] * 9
        if block < 7:
            return [1] + [2] * 8
        return [1] + [2] + [3] * 7 if block < 11 else [1] + [3] * 8
    if method == "adaptive":
        remaining = Counter({i: 36 for i in LEVELS})
        remaining.subtract(v for group in prior for v in group)
        result = []
        for _ in range(9):
            weights = [remaining[i] * (losses.get(str(i), 1.0) + 0.01) for i in LEVELS]
            chosen = rng.choices(LEVELS, weights, k=1)[0]
            result.append(chosen)
            remaining[chosen] -= 1
        return result
    return list(LEVELS) * 3


class Schedule:
    """Reconstruct an interrupted block from the log and a deterministic local seed."""

    def __init__(self, rows, method, seed):
        if method not in SMALL + NANO or any(r.split != "train" for r in rows):
            raise ValueError("expected a known method and training rows only")
        self.bins = {i: [j for j, r in enumerate(rows) if r.level == i] for i in LEVELS}
        if {len(v) for v in self.bins.values()} != {108}:
            raise ValueError("schedule requires three bins of 108 examples")
        self.method = method
        self.seed = seed
        self.block = -1

    def sample(self, step, cfg: Settings, log):
        if (
            cfg.batch != 18
            or cfg.accumulate != 1
            or cfg.validate_every != 54
            or cfg.steps != 648
        ):
            raise ValueError("schedule requires the frozen decoder budget")
        block, idx = divmod(step - 1, 54)
        if block != self.block:
            groups = log.setdefault("passes", [])
            if len(groups) == block:
                losses = log["history"][-1]["validation"] if block else {}
                plan = allocation(
                    self.method,
                    block,
                    groups,
                    losses,
                    random.Random(f"adaptive/{self.seed}/{block}"),
                )
                groups.append(plan)
            visits = Counter(v for g in groups[:block] for v in g)
            batch = []
            for v in groups[block]:
                batch.extend((j, visits[v]) for j in self.bins[v])
                visits[v] += 1
            random.Random(f"batch/{self.seed}/{block}").shuffle(batch)
            self.batch = batch
            self.block = block
        pairs = self.batch[idx * cfg.batch : (idx + 1) * cfg.batch]
        for index, occurrence in pairs:
            key = str(index)
            log["exposure"][key] = log["exposure"].get(key, 0) + 1
            if not 0 <= occurrence < 36:
                raise ValueError("exposure budget exceeded")
        return pairs
