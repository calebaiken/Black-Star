"""Explicit structural/episodic memory for verified derivations.

Memory is intentionally small and auditable: records store the operator
histogram of a *source* expression (numeric coefficients and variable names are
erased), the verified primitive rule sequence, and the task id used only to
prevent retrieving a task's own record.  Retrieval proposes rule sequences as
plans that the engine verifies step by step within the same resource budget as
search; memory never asserts that a plan is valid.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from ..mir import Store, parse
from .tasks import TaskSpec

OPS = (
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
INDEX = {op: i for i, op in enumerate(OPS)}


def structural_signature(store: Store, nid: int) -> tuple[tuple[float, ...], str, int]:
    """Operator-share histogram, root operator and variable count.

    Coefficients, variable names, addresses and task identifiers are not used.
    """
    counts = [0] * len(OPS)
    seen: set[int] = set()
    stack = [nid]
    variables: set[str] = set()
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        node = store.get(current)
        if node.op == "var":
            variables.add(str(node.value))
        if node.op in INDEX:
            counts[INDEX[node.op]] += 1
        stack.extend(node.args)
    total = max(1, sum(counts))
    return tuple(round(c / total, 6) for c in counts), store.get(nid).op, len(variables)


def _cosine(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


@dataclass(frozen=True)
class MemoryRecord:
    task_id: str
    signature: tuple[float, ...]
    root_op: str
    variable_count: int
    rules: tuple[str, ...]
    prim_steps: int
    plan_origin: str | None = None

    def to_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "root_op": self.root_op,
            "variable_count": self.variable_count,
            "rules": list(self.rules),
            "prim_steps": self.prim_steps,
            "signature": list(self.signature),
        }


class StructuralMemory:
    """Compact nearest-structure index over verified primitive rule sequences."""

    def __init__(self, records: list[MemoryRecord] | tuple[MemoryRecord, ...] = ()) -> None:
        self.records: list[MemoryRecord] = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def add(self, task: TaskSpec, rules: tuple[str, ...] | list[str]) -> bool:
        sequence = tuple(rules)
        if not sequence:
            return False
        store = Store()
        source = parse(store, task.source)
        signature, root_op, variable_count = structural_signature(store, source)
        for existing in self.records:
            if (
                existing.task_id == task.id
                and existing.signature == signature
                and existing.rules == sequence
            ):
                return False
        self.records.append(
            MemoryRecord(
                task_id=task.id,
                signature=signature,
                root_op=root_op,
                variable_count=variable_count,
                rules=sequence,
                prim_steps=len(sequence),
            )
        )
        return True

    def score(self, task: TaskSpec, record: MemoryRecord) -> float:
        store = Store()
        source = parse(store, task.source)
        signature, root_op, variable_count = structural_signature(store, source)
        return (
            _cosine(signature, record.signature)
            + (0.15 if root_op == record.root_op else 0.0)
            + 0.05
            * (
                1.0
                - abs(variable_count - record.variable_count)
                / max(1, variable_count, record.variable_count)
            )
        )

    def retrieve(
        self, task: TaskSpec, k: int = 4, *, exclude_ids: tuple[str, ...] = ()
    ) -> list[tuple[float, MemoryRecord]]:
        excluded = set(exclude_ids) | {task.id}
        scored = [
            (self.score(task, record), record)
            for record in self.records
            if record.task_id not in excluded and record.plan_origin not in excluded
        ]
        scored.sort(
            key=lambda item: (
                -item[0],
                item[1].prim_steps,
                item[1].rules,
                item[1].task_id,
            )
        )
        return scored[: max(0, int(k))]

    def plans(
        self, task: TaskSpec, k: int = 4, *, exclude_ids: tuple[str, ...] = ()
    ) -> tuple[tuple[str, ...], ...]:
        out: list[tuple[str, ...]] = []
        for _, record in self.retrieve(task, k=k, exclude_ids=exclude_ids):
            if record.rules not in out:
                out.append(record.rules)
        return tuple(out)

    def shuffled(self, seed: int = 0) -> StructuralMemory:
        """Control memory with rule sequences permuted across signatures."""
        rng = random.Random(seed)
        plans = list(self.records)
        rng.shuffle(plans)
        return StructuralMemory(
            [
                MemoryRecord(
                    task_id=record.task_id,
                    plan_origin=plans[i].plan_origin or plans[i].task_id,
                    signature=record.signature,
                    root_op=record.root_op,
                    variable_count=record.variable_count,
                    rules=plans[i].rules,
                    prim_steps=len(plans[i].rules),
                )
                for i, record in enumerate(self.records)
            ]
        )

    def to_dict(self) -> dict:
        return {"size": len(self.records), "records": [r.to_dict() for r in self.records]}


__all__ = ["MemoryRecord", "StructuralMemory", "structural_signature"]
