"""Bounded reasoning engine over verified primitives and consolidated macros.

All search methods share the same task parser, assumptions, action generator
and independent per-step verifier.  A solution is accepted only after the
flattened primitive trace is replayed from scratch by ``verify_trace``; engine
success flags are never sufficient evidence.
"""

from __future__ import annotations

import hashlib
import heapq
import random
import time
from dataclasses import dataclass, field

from ..mir import Assumptions, Store, parse
from .macro import Macro, TraceExample, macro_action
from .policy import LearnedPolicy, heuristic_distance
from .rules import RULE_ORDER, Action, apply_rule, raw_actions
from .tasks import TaskSpec
from .verify import ProofStep, Verification, verify_primitive, verify_trace

METHODS = (
    "dfs_catalog",
    "dfs_size",
    "dfs_learned",
    "best_first_h",
    "beam_h",
    "random_valid",
)


@dataclass(frozen=True)
class Budget:
    max_states: int = 60
    max_verifications: int = 500
    max_depth: int = 8
    max_prim_steps: int = 24

    def to_dict(self) -> dict:
        return {
            "max_states": self.max_states,
            "max_verifications": self.max_verifications,
            "max_depth": self.max_depth,
            "max_prim_steps": self.max_prim_steps,
        }


@dataclass
class SearchResult:
    task_id: str
    method: str
    use_macros: bool
    macro_library: tuple[str, ...]
    solved: bool
    conditional_only: bool
    reason: str
    states_expanded: int
    states_generated: int
    actions_generated: int
    verifications: int
    verifier_cache_hits: int
    goal_checks: int
    replay_calls: int
    prim_steps: int
    depth: int
    macro_applications: int
    elapsed_s: float
    cpu_s: float = 0.0
    replay_steps: int = 0
    proof_steps: tuple[ProofStep, ...] = ()
    final: str = ""
    residual_guards: tuple[str, ...] = ()
    replay_status: str = ""
    trace_rules: tuple[str, ...] = ()
    trace_states: tuple[int, ...] = ()
    trace_assumptions: tuple[Assumptions, ...] = ()
    budget: dict = field(default_factory=dict)
    plans_tried: int = 0
    plan_steps: int = 0
    solved_by_plan: bool = False

    def to_dict(self, include_proof: bool = False) -> dict:
        out = {
            "task_id": self.task_id,
            "method": self.method,
            "use_macros": self.use_macros,
            "macro_library": list(self.macro_library),
            "solved": self.solved,
            "conditional_only": self.conditional_only,
            "reason": self.reason,
            "states_expanded": self.states_expanded,
            "states_generated": self.states_generated,
            "actions_generated": self.actions_generated,
            "verifications": self.verifications,
            "verifier_cache_hits": self.verifier_cache_hits,
            "goal_checks": self.goal_checks,
            "replay_calls": self.replay_calls,
            "prim_steps": self.prim_steps,
            "depth": self.depth,
            "macro_applications": self.macro_applications,
            "elapsed_s": round(self.elapsed_s, 6),
            "cpu_s": round(self.cpu_s, 6),
            "replay_steps": self.replay_steps,
            "final": self.final,
            "residual_guards": list(self.residual_guards),
            "replay_status": self.replay_status,
            "budget": self.budget,
            "plans_tried": self.plans_tried,
            "plan_steps": self.plan_steps,
            "solved_by_plan": self.solved_by_plan,
            "trace_rules": list(self.trace_rules),
        }
        if include_proof:
            out["proof_steps"] = [
                {
                    "rule": step.rule,
                    "before": step.before,
                    "after": step.after,
                    "guards": list(step.guards),
                    "var": step.var,
                    "target": step.target,
                    "replacement": step.replacement,
                    "macro": step.macro,
                    "address": list(step.address),
                }
                for step in self.proof_steps
            ]
        return out


@dataclass
class _Node:
    nid: int
    assumptions: Assumptions
    depth: int
    prim_steps: int
    steps: tuple[ProofStep, ...]
    macro_steps: int
    state_trace: tuple[tuple[int, Assumptions], ...]
    rule_trace: tuple[str, ...]


def _macro_specs(macros) -> list[tuple[str, tuple[str, ...]]]:
    specs: list[tuple[str, tuple[str, ...]]] = []
    seen: set[str] = set()
    for macro in macros:
        if isinstance(macro, Macro):
            name, rules = macro.name, tuple(macro.rules)
        elif isinstance(macro, str):
            # Primitive identifiers themselves contain underscores.
            rest = macro.removeprefix("s_").removeprefix("m_")
            parts = []
            while rest:
                rule = next(
                    (r for r in RULE_ORDER if rest == r or rest.startswith(r + "_")), None
                )
                if rule is None:
                    raise ValueError(f"unknown macro sequence {macro!r}")
                parts.append(rule)
                rest = rest[len(rule) + 1 :]
            rules = tuple(parts)
            name = macro
        else:
            rules = tuple(macro)
            name = "m_" + "_".join(rules)
        if name in seen or not rules:
            continue
        seen.add(name)
        specs.append((name, rules))
    # Longer compositions first, then stable lexical order.
    specs.sort(key=lambda item: (-len(item[1]), item[0]))
    return specs


class Engine:
    """Shared-state search with independent per-step and replay verification."""

    def __init__(
        self,
        macros: tuple = (),
        *,
        use_macros: bool = True,
        budget: Budget | None = None,
        beam_width: int = 3,
    ) -> None:
        self.budget = budget or Budget()
        self.default_use_macros = bool(use_macros)
        self._all_macro_specs = _macro_specs(macros)
        self.macro_specs = self._all_macro_specs if self.default_use_macros else []
        self.macro_library = tuple(name for name, _ in self.macro_specs)
        self.use_macros = bool(self.macro_specs)
        self.beam_width = max(1, int(beam_width))
        self._store: Store | None = None
        self._cache: dict[tuple, Verification] = {}
        self.verifications = 0
        self.cache_hits = 0
        self.actions_generated = 0
        self.states_generated = 0

    # -- task setup ---------------------------------------------------------

    def _setup(self, task: TaskSpec):
        store = Store()
        source = parse(store, task.source)
        target = parse(store, task.target)
        substitutions = tuple((name, parse(store, expr)) for name, expr in task.substitutions)
        self._store = store
        self._cache = {}
        self.verifications = 0
        self.cache_hits = 0
        self.goal_checks = 0
        self.actions_generated = 0
        self.states_generated = 0
        self.replay_calls = 0
        target_sexp = store.get(target).sexp
        start = _Node(
            nid=source,
            assumptions=task.assumptions,
            depth=0,
            prim_steps=0,
            steps=(),
            macro_steps=0,
            state_trace=((source, task.assumptions),),
            rule_trace=(),
        )
        return store, source, target, target_sexp, substitutions, start

    # -- actions and verification ------------------------------------------

    def _candidate_actions(
        self, store: Store, nid: int, substitutions, var: str | None
    ) -> list[Action]:
        actions: list[Action] = []
        if self.macro_specs:
            for name, rules in self.macro_specs:
                action = macro_action(
                    store,
                    nid,
                    rules,
                    var=var,
                    substitutions=substitutions,
                )
                if action is not None:
                    actions.append(
                        Action(
                            rule=name,
                            result=action.result,
                            guards=action.guards,
                            address=action.address,
                            macro=name,
                            steps=action.steps,
                        )
                    )
        actions.extend(raw_actions(store, nid, var=var, substitutions=substitutions))
        return actions

    def _verify_subaction(
        self, store: Store, before: int, action: Action, assumptions: Assumptions
    ) -> tuple[Verification | None, bool]:
        guards = tuple(store.render(nid) for _, nid in action.guards)
        key = (
            before,
            action.rule,
            action.result,
            assumptions.excluded,
            action.var,
            action.target,
            action.replacement,
            guards,
        )
        cached = self._cache.get(key)
        if cached is not None:
            self.cache_hits += 1
            return cached, False
        if self.verifications >= self.budget.max_verifications:
            return None, True
        check = verify_primitive(
            store,
            before,
            rule=action.rule,
            after=action.result,
            assumptions=assumptions,
            var=action.var,
            target=action.target,
            replacement=action.replacement,
            guards=guards,
        )
        self.verifications += 1
        self._cache[key] = check
        return check, False

    def _expand_action(
        self, store: Store, node: _Node, action: Action
    ) -> tuple[_Node | None, str]:
        """Verify all primitive substeps of ``action`` under running guards."""
        current = node.nid
        active = node.assumptions
        steps = list(node.steps)
        state_trace = list(node.state_trace)
        rule_trace = list(node.rule_trace)
        macro_steps = node.macro_steps + (1 if action.macro is not None else 0)
        subactions = action.steps if action.steps else (action,)
        for sub in subactions:
            if node.prim_steps + len(steps) - len(node.steps) >= self.budget.max_prim_steps:
                return None, "prim_budget"
            check, exhausted = self._verify_subaction(store, current, sub, active)
            if exhausted:
                return None, "verification_budget"
            if check is None or not check.ok:
                return None, "invalid"
            step_guards = tuple(store.render(nid) for _, nid in sub.guards)
            steps.append(
                ProofStep(
                    rule=sub.rule,
                    before=store.render(current),
                    after=store.render(sub.result),
                    guards=step_guards,
                    var=sub.var,
                    target=sub.target,
                    replacement=sub.replacement,
                    macro=action.macro,
                    address=sub.address,
                )
            )
            active = check.assumptions
            current = sub.result
            state_trace.append((current, active))
            rule_trace.append(sub.rule)
        if len(steps) == len(node.steps):
            return None, "noop"
        child = _Node(
            nid=current,
            assumptions=active,
            depth=node.depth + 1,
            prim_steps=node.prim_steps + len(subactions),
            steps=tuple(steps),
            macro_steps=macro_steps,
            state_trace=tuple(state_trace),
            rule_trace=tuple(rule_trace),
        )
        return child, "ok"

    # -- ordering -----------------------------------------------------------

    def _ordered(
        self,
        store,
        node: _Node,
        actions: list[Action],
        target: int,
        method: str,
        task: TaskSpec,
        target_sexp: str,
    ):
        if not actions:
            return []
        if method == "dfs_catalog":
            return actions
        if method == "dfs_size":
            return sorted(
                actions,
                key=lambda a: (
                    store.get(a.result).size,
                    a.primitive_steps,
                    0 if a.macro is not None else 1,
                    a.rule,
                ),
            )
        if method == "dfs_learned":
            policy: LearnedPolicy = self._policy  # type: ignore[attr-defined]
            order = policy.order(store, node.nid, actions, target)
            return [actions[i] for i in order]
        if method == "random_valid":
            seed = int.from_bytes(hashlib.sha256(task.id.encode("utf-8")).digest()[:8], "big")
            shuffled = list(actions)
            random.Random(seed).shuffle(shuffled)
            return shuffled
        return actions

    def _heuristic(self, store: Store, nid: int, target: int) -> float:
        return heuristic_distance(store, nid, target)

    # -- public API ---------------------------------------------------------

    def solve(
        self,
        task: TaskSpec,
        method: str = "dfs_catalog",
        *,
        policy: LearnedPolicy | None = None,
        use_macros: bool | None = None,
        plans: tuple[tuple[str, ...], ...] | list[tuple[str, ...]] = (),
    ) -> SearchResult:
        if method not in METHODS:
            raise ValueError(f"unknown method {method!r}")
        if method == "dfs_learned" and policy is None:
            raise ValueError("dfs_learned requires a trained policy")
        if policy is not None:
            self._policy = policy
        active_macros = (
            self._all_macro_specs
            if (self.default_use_macros if use_macros is None else use_macros)
            else []
        )
        self.macro_specs = active_macros
        self.macro_library = tuple(name for name, _ in active_macros)
        self.use_macros = bool(active_macros)
        cpu_start = time.process_time()
        t0 = time.perf_counter()
        store, source, target, target_sexp, substitutions, start = self._setup(task)
        var = task.variable
        target_nid = target
        solved_node: _Node | None = None
        reason = "frontier_exhausted"
        states_expanded = 0
        plans_tried = 0
        plan_steps = 0
        solved_by_plan = False

        def make_child(node: _Node, action: Action):
            if node.depth >= self.budget.max_depth:
                return None, "depth"
            if node.prim_steps + action.primitive_steps > self.budget.max_prim_steps:
                return None, "prim_budget"
            child, why = self._expand_action(store, node, action)
            if child is None:
                return None, why
            self.states_generated += 1
            return child, "ok"

        def is_goal(node: _Node) -> bool:
            # Structural canonical-form goal: rewriting searches reach the
            # requested canonical target; semantic equivalence alone is not a
            # goal test (every identity task starts equivalent to its target).
            self.goal_checks += 1
            return store.get(node.nid).sexp == target_sexp

        def finish(node: _Node | None, why: str) -> SearchResult:
            chosen = node
            if chosen is not None:
                check = verify_trace(
                    task.source,
                    task.target,
                    chosen.steps,
                    task.assumptions,
                    variable=task.variable,
                    substitutions=task.substitutions,
                )
                self.replay_calls += 1
                if check.ok and check.total:
                    solved, conditional, replay_status = True, False, "verified"
                    residual = check.residual_guards
                    reason_out = "solved"
                elif check.ok:
                    solved, conditional, replay_status = False, True, "verified_conditional"
                    residual = check.residual_guards
                    reason_out = "conditional_only"
                else:
                    solved, conditional, replay_status = False, False, check.status
                    residual = check.residual_guards
                    reason_out = "replay_failed"
            else:
                solved, conditional, replay_status = False, False, "not_solved"
                residual = ()
                reason_out = why
            return SearchResult(
                task_id=task.id,
                method=method,
                use_macros=bool(self.macro_specs),
                macro_library=self.macro_library,
                solved=solved,
                conditional_only=conditional,
                reason=reason_out,
                states_expanded=states_expanded,
                states_generated=self.states_generated,
                actions_generated=self.actions_generated,
                verifications=self.verifications,
                verifier_cache_hits=self.cache_hits,
                goal_checks=self.goal_checks,
                replay_calls=self.replay_calls,
                replay_steps=sum(r["rule"] != "conclusion" for r in check.step_reports)
                if chosen is not None
                else 0,
                cpu_s=time.process_time() - cpu_start,
                prim_steps=chosen.prim_steps if chosen is not None else 0,
                depth=chosen.depth if chosen is not None else 0,
                macro_applications=chosen.macro_steps if chosen is not None else 0,
                elapsed_s=time.perf_counter() - t0,
                proof_steps=chosen.steps if chosen is not None else (),
                final=store.render(chosen.nid) if chosen is not None else store.render(source),
                residual_guards=tuple(residual),
                replay_status=replay_status,
                trace_rules=chosen.rule_trace if chosen is not None else (),
                trace_states=tuple(nid for nid, _ in chosen.state_trace)
                if chosen is not None
                else (),
                trace_assumptions=tuple(a for _, a in chosen.state_trace)
                if chosen is not None
                else (),
                budget=self.budget.to_dict(),
                plans_tried=plans_tried,
                plan_steps=plan_steps,
                solved_by_plan=solved_by_plan and solved,
            )

        # -- explicit memory plans (verified step by step, same budget) ------
        if plans:
            clean_plans: list[tuple[str, ...]] = []
            for plan in plans:
                seq = tuple(plan)
                if seq and seq not in clean_plans:
                    clean_plans.append(seq)
            for seq in clean_plans:
                if solved_node is not None:
                    break
                if (
                    states_expanded >= self.budget.max_states
                    or self.verifications >= self.budget.max_verifications
                ):
                    break
                plans_tried += 1
                node = start
                failed = "plan_no_goal"
                for rule in seq:
                    if states_expanded >= self.budget.max_states:
                        failed = "state_budget"
                        break
                    if self.verifications >= self.budget.max_verifications:
                        failed = "verification_budget"
                        break
                    action = apply_rule(
                        store, node.nid, rule, var=var, substitutions=substitutions
                    )
                    if action is None:
                        failed = "plan_inapplicable"
                        break
                    states_expanded += 1
                    plan_steps += 1
                    child, why = make_child(node, action)
                    if child is None:
                        failed = why
                        break
                    node = child
                    if is_goal(node):
                        solved_node = node
                        reason = "solved"
                        solved_by_plan = True
                        break
                if solved_node is not None:
                    break
                if failed in {"state_budget", "verification_budget"}:
                    reason = failed
                    break
            if solved_node is not None:
                return finish(solved_node, reason)
            if reason in {"state_budget", "verification_budget"}:
                return finish(None, reason)

        # -- DFS family -----------------------------------------------------
        if method in {"dfs_catalog", "dfs_size", "dfs_learned", "random_valid"}:
            stack: list[_Node] = [start]
            seen = {(start.nid, start.assumptions.excluded)}
            while stack:
                if states_expanded >= self.budget.max_states:
                    reason = "state_budget"
                    break
                if self.verifications >= self.budget.max_verifications:
                    reason = "verification_budget"
                    break
                node = stack.pop()
                if is_goal(node):
                    solved_node = node
                    reason = "solved"
                    break
                states_expanded += 1
                candidates = self._candidate_actions(store, node.nid, substitutions, var)
                self.actions_generated += len(candidates)
                ordered = self._ordered(
                    store, node, candidates, target_nid, method, task, target_sexp
                )
                children: list[tuple[_Node, Action]] = []
                budget_exhausted = False
                for action in ordered:
                    child, why = make_child(node, action)
                    if why == "verification_budget":
                        budget_exhausted = True
                        break
                    if child is None:
                        continue
                    key = (child.nid, child.assumptions.excluded)
                    if key in seen:
                        continue
                    seen.add(key)
                    children.append((child, action))
                    if is_goal(child):
                        solved_node = child
                        reason = "solved"
                        break
                if solved_node is not None:
                    break
                if budget_exhausted:
                    reason = "verification_budget"
                    break
                for child, _ in reversed(children):
                    stack.append(child)
            return finish(solved_node, reason)

        # -- best-first heuristic search -----------------------------------
        if method == "best_first_h":
            heap: list[tuple[float, int, int, _Node]] = []
            counter = 0
            h0 = self._heuristic(store, start.nid, target_nid)
            heapq.heappush(heap, (h0, 0, counter, start))
            seen = {(start.nid, start.assumptions.excluded)}
            while heap:
                if self.verifications >= self.budget.max_verifications:
                    reason = "verification_budget"
                    break
                _, _, _, node = heapq.heappop(heap)
                if is_goal(node):
                    solved_node = node
                    reason = "solved"
                    break
                if states_expanded >= self.budget.max_states:
                    reason = "state_budget"
                    break
                states_expanded += 1
                candidates = self._candidate_actions(store, node.nid, substitutions, var)
                self.actions_generated += len(candidates)
                expanded_children: list[_Node] = []
                budget_exhausted = False
                for action in candidates:
                    child, why = make_child(node, action)
                    if why == "verification_budget":
                        budget_exhausted = True
                        break
                    if child is None:
                        continue
                    key = (child.nid, child.assumptions.excluded)
                    if key in seen:
                        continue
                    seen.add(key)
                    expanded_children.append(child)
                    if is_goal(child):
                        solved_node = child
                        reason = "solved"
                        break
                if solved_node is not None:
                    break
                if budget_exhausted:
                    reason = "verification_budget"
                    break
                for child in expanded_children:
                    counter += 1
                    heapq.heappush(
                        heap,
                        (
                            self._heuristic(store, child.nid, target_nid),
                            child.prim_steps,
                            counter,
                            child,
                        ),
                    )
            return finish(solved_node, reason)

        # -- beam search ----------------------------------------------------
        if method == "beam_h":
            frontier: list[_Node] = [start]
            seen = {(start.nid, start.assumptions.excluded)}
            for _ in range(self.budget.max_depth):
                if not frontier:
                    reason = "frontier_exhausted"
                    break
                if self.verifications >= self.budget.max_verifications:
                    reason = "verification_budget"
                    break
                if states_expanded >= self.budget.max_states:
                    reason = "state_budget"
                    break
                next_frontier: list[_Node] = []
                for node in frontier:
                    if states_expanded >= self.budget.max_states:
                        reason = "state_budget"
                        break
                    if self.verifications >= self.budget.max_verifications:
                        reason = "verification_budget"
                        break
                    states_expanded += 1
                    candidates = self._candidate_actions(store, node.nid, substitutions, var)
                    self.actions_generated += len(candidates)
                    for action in candidates:
                        child, why = make_child(node, action)
                        if why == "verification_budget":
                            reason = "verification_budget"
                            break
                        if child is None:
                            continue
                        key = (child.nid, child.assumptions.excluded)
                        if key in seen:
                            continue
                        seen.add(key)
                        if is_goal(child):
                            solved_node = child
                            reason = "solved"
                            break
                        next_frontier.append(child)
                    if solved_node is not None or reason == "verification_budget":
                        break
                if solved_node is not None:
                    break
                if reason == "verification_budget":
                    break
                if not next_frontier:
                    reason = "frontier_exhausted"
                    break
                next_frontier.sort(
                    key=lambda n: (
                        self._heuristic(store, n.nid, target_nid),
                        n.prim_steps,
                        n.nid,
                    )
                )
                frontier = next_frontier[: self.beam_width]
            else:
                if solved_node is None:
                    reason = "depth_budget"
            return finish(solved_node, reason)

        raise ValueError(method)  # pragma: no cover

    @property
    def last_store(self) -> Store:
        """Store used by the most recent ``solve`` call (for trace extraction)."""
        if self._store is None:
            raise RuntimeError("no solve has run yet")
        return self._store

    def build_trace(self, task: TaskSpec, result: SearchResult) -> TraceExample:
        """Build a trace record from the *immediately preceding* solve call."""
        if self._store is None or result.task_id != task.id:
            raise RuntimeError("call solve(task) immediately before build_trace")
        store = self._store
        subs = tuple((name, parse(store, expr)) for name, expr in task.substitutions)
        return TraceExample(
            task_id=task.id,
            group=task.shape,
            rules=tuple(result.trace_rules),
            states=tuple(result.trace_states),
            store=store,
            assumptions_at=tuple(result.trace_assumptions),
            var=task.variable,
            substitutions=subs,
        )


def solve_task(
    task: TaskSpec,
    method: str = "dfs_catalog",
    *,
    macros: tuple = (),
    use_macros: bool = True,
    budget: Budget | None = None,
    policy: LearnedPolicy | None = None,
    beam_width: int = 3,
) -> SearchResult:
    """Convenience wrapper creating an engine per task."""
    engine = Engine(macros=macros, use_macros=use_macros, budget=budget, beam_width=beam_width)
    return engine.solve(task, method=method, policy=policy)


__all__ = ["METHODS", "Budget", "Engine", "SearchResult", "solve_task"]
