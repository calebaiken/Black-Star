"""Consolidation of verified primitive derivations into reusable macros.

A macro is a *composition of supplied deterministic rules*, abstracted from
the constants, variables and intermediate values of the training problems on
which it was observed.  Mining only proposes candidate rule sequences; every
proposal is validated by replaying it on the observed training occurrences
through the independent step verifier.  Retention on development tasks is
handled by the experiment driver, never here.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..mir import Assumptions, Store
from .rules import Action, apply_macro, apply_rule
from .verify import verify_primitive


@dataclass(frozen=True)
class Macro:
    name: str
    rules: tuple[str, ...]
    support_groups: tuple[str, ...]
    support_tasks: int
    occurrences: int
    validated_occurrences: int
    validation_ok: bool

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "rules": list(self.rules),
            "support_groups": list(self.support_groups),
            "support_tasks": self.support_tasks,
            "occurrences": self.occurrences,
            "validated_occurrences": self.validated_occurrences,
            "validation_ok": self.validation_ok,
        }


@dataclass(frozen=True)
class TraceExample:
    task_id: str
    group: str
    rules: tuple[str, ...]
    states: tuple[int, ...]
    store: Store
    assumptions_at: tuple[Assumptions, ...]
    var: str | None = None
    substitutions: tuple[tuple[str, int], ...] = ()


def _validate_candidate(
    skeleton: tuple[str, ...],
    occurrences: list[tuple[TraceExample, int]],
    limit: int = 24,
) -> tuple[int, int]:
    """Replay a macro skeleton on sampled occurrences with independent checks."""
    tested = 0
    passed = 0
    for trace, start in occurrences[:limit]:
        tested += 1
        current = trace.states[start]
        assumptions = trace.assumptions_at[start]
        ok = True
        for offset, rule in enumerate(skeleton):
            state = trace.states[start + offset]
            if state != current:
                ok = False
                break
            action = apply_rule(
                trace.store,
                current,
                rule,
                var=trace.var,
                substitutions=trace.substitutions,
            )
            if action is None or action.result != trace.states[start + offset + 1]:
                ok = False
                break
            guard_labels = tuple(trace.store.render(nid) for _, nid in action.guards)
            check = verify_primitive(
                trace.store,
                current,
                rule=rule,
                after=action.result,
                assumptions=assumptions,
                var=action.var,
                target=action.target,
                replacement=action.replacement,
                guards=guard_labels,
            )
            if not check.ok:
                ok = False
                break
            assumptions = check.assumptions
            current = action.result
        if ok:
            passed += 1
    return passed, tested


def mine_macros(
    traces: list[TraceExample],
    *,
    min_length: int = 2,
    max_length: int = 4,
    min_groups: int = 2,
    min_tasks: int = 3,
    max_macros: int = 12,
    max_occurrences_per_candidate: int = 24,
) -> list[Macro]:
    """Mine frequently recurring verified rule compositions from traces."""
    skeletons: dict[tuple[str, ...], dict] = {}
    for trace in traces:
        rules = trace.rules
        for length in range(min_length, min(max_length, len(rules)) + 1):
            for start in range(len(rules) - length + 1):
                piece = tuple(rules[start : start + length])
                if len(set(piece)) == 1:
                    continue
                entry = skeletons.setdefault(
                    piece,
                    {"groups": set(), "tasks": set(), "occurrences": 0, "examples": []},
                )
                entry["groups"].add(trace.group)
                entry["tasks"].add(trace.task_id)
                entry["occurrences"] += 1
                if len(entry["examples"]) < max_occurrences_per_candidate:
                    entry["examples"].append((trace, start))
    candidates = [
        (piece, entry)
        for piece, entry in skeletons.items()
        if len(entry["groups"]) >= min_groups and len(entry["tasks"]) >= min_tasks
    ]
    # Prefer broad support, then shorter / safer sequences.
    candidates.sort(
        key=lambda item: (
            -len(item[1]["groups"]),
            -len(item[1]["tasks"]),
            -item[1]["occurrences"],
            len(item[0]),
            item[0],
        )
    )
    macros: list[Macro] = []
    for piece, entry in candidates[:max_macros]:
        passed, tested = _validate_candidate(piece, entry["examples"])
        ok = passed == tested and tested > 0
        macros.append(
            Macro(
                name="m_" + "_".join(piece),
                rules=piece,
                support_groups=tuple(sorted(entry["groups"])),
                support_tasks=len(entry["tasks"]),
                occurrences=entry["occurrences"],
                validated_occurrences=passed,
                validation_ok=ok,
            )
        )
    return macros


def macro_action(
    store: Store,
    state: int,
    macro: Macro | tuple[str, ...] | str,
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
) -> Action | None:
    if isinstance(macro, Macro):
        rules = macro.rules
        name = macro.name
    elif isinstance(macro, str):
        rules = tuple(macro.split("_")[1:])
        name = macro
    else:
        rules = macro
        name = "m_" + "_".join(rules)
    return apply_macro(store, state, rules, var=var, substitutions=substitutions, name=name)


def macro_actions(
    store: Store,
    state: int,
    macros: tuple[Macro, ...] | list[Macro],
    *,
    var: str | None = None,
    substitutions: tuple[tuple[str, int], ...] = (),
) -> list[Action]:
    out: list[Action] = []
    for macro in macros:
        action = macro_action(store, state, macro, var=var, substitutions=substitutions)
        if action is not None:
            out.append(action)
    return out


__all__ = [
    "Macro",
    "TraceExample",
    "macro_action",
    "macro_actions",
    "mine_macros",
]
