"""Tests for deterministic skills, verified search, macros and explicit memory."""

import math

from blackstar.mir import Assumptions, Store, parse
from blackstar.skills.engine import Budget, Engine
from blackstar.skills.macro import Macro, macro_action, mine_macros
from blackstar.skills.memory import StructuralMemory, structural_signature
from blackstar.skills.policy import (
    LearnedPolicy,
    RankExample,
    action_features,
    train_ranknet,
)
from blackstar.skills.rules import RULE_ORDER, apply_rule
from blackstar.skills.tasks import (
    ALGEBRA_SHAPES,
    PHYSICS_SHAPES,
    materialize_task,
)
from blackstar.skills.verify import ProofStep, verify_trace


def _task(source, intended, *, variable=None, substitutions=(), task_id="t0", shape="s0"):
    return materialize_task(
        task_id,
        shape,
        "test",
        shape,
        "test",
        "algebra",
        source,
        intended,
        variable=variable,
        substitutions=substitutions,
    )


def test_factor_and_fraction_tasks_round_trip():
    task = _task(
        "(x + 1)*(x + 2) + (x + 1)*(x + 3)",
        ("factor_common", "collect_terms"),
    )
    assert task.target == "(((2 * x) + 5) * (1 + x))"
    check = Engine(budget=Budget(max_states=20, max_verifications=100)).solve(
        task, method="best_first_h"
    )
    assert check.solved
    assert check.replay_status == "verified"
    fraction = _task("1/(x + 1) + 1/(x + 4)", ("add_fractions", "collect_terms"))
    assert fraction.target == "(((2 * x) + 5) / ((1 + x) * (4 + x)))"


def test_substitution_task_cancels_to_zero():
    task = _task(
        "w*z*u + 2*p*q*z",
        ("substitute", "cancel_product", "collect_terms"),
        substitutions=(("u", "-(2*p*q)/w"),),
    )
    assert task.target == "0"
    result = Engine(budget=Budget(max_states=20, max_verifications=100)).solve(
        task, method="best_first_h"
    )
    assert result.solved
    assert result.prim_steps == 3
    assert result.trace_rules == ("substitute", "cancel_product", "collect_terms")
    dfs_result = Engine(budget=Budget(max_states=30, max_verifications=150)).solve(
        task, method="dfs_catalog"
    )
    assert dfs_result.solved and dfs_result.replay_status == "verified"


def test_derivative_task_and_invalid_step_rejection():
    task = _task("(x + 2)**3", ("differentiate", "arith"), variable="x")
    engine = Engine(budget=Budget(max_states=20, max_verifications=100))
    result = engine.solve(task, method="best_first_h")
    assert result.solved
    assert result.trace_rules == ("differentiate", "arith")
    steps = list(result.proof_steps)
    assert verify_trace(
        task.source,
        task.target,
        steps,
        task.assumptions,
        variable=task.variable,
        substitutions=task.substitutions,
    ).ok
    bad = list(steps)
    bad[0] = ProofStep(
        rule=steps[0].rule,
        before=steps[0].before,
        after="987654321",
        guards=steps[0].guards,
        var=steps[0].var,
        target=steps[0].target,
        replacement=steps[0].replacement,
    )
    assert not verify_trace(
        task.source,
        task.target,
        bad,
        task.assumptions,
        variable=task.variable,
        substitutions=task.substitutions,
    ).ok
    wrong_goal = verify_trace(
        task.source,
        "42",
        steps,
        task.assumptions,
        variable=task.variable,
        substitutions=task.substitutions,
    )
    assert not (wrong_goal.ok and wrong_goal.total)


def test_explicit_plan_replay_uses_same_verification_gate():
    task = _task("(x + 2)**3", ("differentiate", "arith"), variable="x")
    engine = Engine(budget=Budget(max_states=12, max_verifications=80))
    result = engine.solve(
        task,
        method="best_first_h",
        use_macros=False,
        plans=[("factor_common", "differentiate"), ("differentiate", "arith")],
    )
    assert result.solved
    assert result.solved_by_plan
    assert result.plans_tried >= 2
    assert result.states_expanded == result.plan_steps


def test_size_cap_keeps_derivative_macro_search_bounded():
    task = _task("(x**2 + 1)/(x - 4)", ("differentiate", "arith"), variable="x")
    macro = Macro(
        name="m_differentiate_arith",
        rules=("differentiate", "arith"),
        support_groups=("derivative_power",),
        support_tasks=2,
        occurrences=2,
        validated_occurrences=2,
        validation_ok=True,
    )
    budget = Budget(max_states=30, max_verifications=100)
    dfs = Engine(macros=(macro,), use_macros=True, budget=budget).solve(
        task, method="dfs_catalog"
    )
    assert dfs.reason in {"solved", "state_budget", "verification_budget", "depth_budget"}
    best = Engine(macros=(macro,), use_macros=True, budget=budget).solve(
        task, method="best_first_h"
    )
    assert best.solved and best.replay_status == "verified"


def test_macro_mining_validates_and_replays_composition():
    tasks = [
        _task(
            "(x + 1)*(x + 2) + (x + 1)*(x + 3)",
            ("factor_common", "collect_terms"),
            task_id="a",
            shape="shape_a",
        ),
        _task(
            "2*(x + 1)*(x + 2) + 2*(x + 1)*(x + 4)",
            ("factor_common", "collect_terms"),
            task_id="b",
            shape="shape_b",
        ),
    ]
    engine = Engine(budget=Budget(max_states=20, max_verifications=100))
    traces = []
    for task in tasks:
        result = engine.solve(task, method="best_first_h")
        assert result.solved
        traces.append(engine.build_trace(task, result))
    macros = mine_macros(traces, min_groups=2, min_tasks=2, max_macros=10)
    found = [m for m in macros if m.rules == ("factor_common", "collect_terms")]
    assert found and found[0].validation_ok
    store = Store()
    state = parse(store, "(x + 2)*(x + 1) + (x + 2)*(x + 5)")
    action = macro_action(store, state, found[0])
    assert action is not None
    assert action.primitive_steps == 2
    assert tuple(step.rule for step in action.steps) == found[0].rules


def test_structural_memory_signature_and_retrieval_controls():
    task_a = _task(
        "(x + 1)*(x + 2) + (x + 1)*(x + 3)",
        ("factor_common", "collect_terms"),
        task_id="a",
        shape="shape_a",
    )
    task_b = _task(
        "w*z*u + 2*p*q*z",
        ("substitute", "cancel_product", "collect_terms"),
        substitutions=(("u", "-(2*p*q)/w"),),
        task_id="b",
        shape="shape_b",
    )
    s1, s2 = Store(), Store()
    assert structural_signature(s1, parse(s1, "x + 2*x + 7")) == structural_signature(
        s2, parse(s2, "y + 5*y + 11")
    )
    memory = StructuralMemory()
    assert memory.add(task_a, ("factor_common", "collect_terms"))
    assert memory.add(task_b, ("substitute", "cancel_product", "collect_terms"))
    assert len(memory) == 2
    assert memory.plans(task_a, k=2) and ("factor_common", "collect_terms") not in memory.plans(
        task_a, k=2
    )
    assert memory.plans(task_b, k=2)[0] == ("factor_common", "collect_terms")
    shuffled = memory.shuffled(seed=1)
    assert [r.rules for r in shuffled.records] != [r.rules for r in memory.records]
    assert sorted(r.rules for r in shuffled.records) == sorted(r.rules for r in memory.records)


def test_compact_policy_ranks_actions_and_trains():
    task = _task("(x + 2)**3", ("differentiate", "arith"), variable="x")
    engine = Engine(budget=Budget(max_states=20, max_verifications=100))
    result = engine.solve(task, method="best_first_h")
    trace = engine.build_trace(task, result)
    store = trace.store
    target = parse(store, task.target)
    subs = tuple((name, parse(store, expr)) for name, expr in task.substitutions)
    from blackstar.skills.rules import raw_actions

    rows = []
    for index, rule in enumerate(trace.rules):
        state = trace.states[index]
        choices = raw_actions(store, state, var=task.variable, substitutions=subs)
        label = next(i for i, action in enumerate(choices) if action.rule == rule)
        features = [action_features(store, state, action, target) for action in choices]
        rows.append(RankExample(group=task.shape, features=features, label=label))
    model, info = train_ranknet(rows, rows, hidden=4, epochs=3, patience=5, seed=1)
    assert info["parameter_count"] > 0
    policy = LearnedPolicy(model)
    action = apply_rule(store, trace.states[0], "differentiate", var="x")
    assert action is not None
    scores = policy.scores(store, trace.states[0], [action], target)
    assert len(scores) == 1 and math.isfinite(scores[0])


def test_split_assignment_is_group_disjoint():
    seen = {}
    for family, shape, split, _ in {**ALGEBRA_SHAPES, **PHYSICS_SHAPES}.values():
        group = f"{family}/{shape}"
        assert group not in seen or seen[group] == split
        seen[group] = split
    assert sum(1 for s in seen.values() if s == "test") == 10
    assert len([s for s in seen.values() if s == "physics"]) == 11
    assert set(RULE_ORDER[:8]) == {
        "arith",
        "collect_terms",
        "expand",
        "factor_common",
        "diff_squares",
        "add_fractions",
        "cancel_common",
        "cancel_product",
    }


def test_assumptions_required_for_cancelling_division_rule():
    store = Store()
    state = parse(store, "x*y/x")
    action = apply_rule(store, state, "cancel_product")
    assert action is not None
    assert action.guards
    assert store.render(action.result) == "y"
    assert len(action.guards) == 1
    base = Assumptions()
    assert not verify_trace(
        "x*y/x", "y", [ProofStep("cancel_product", "x*y/x", "y")], base
    ).total
    verified = verify_trace(
        "x*y/x",
        "y",
        [ProofStep("cancel_product", "x*y/x", "y", guards=("x",))],
        Assumptions(nonzero=frozenset({"x"})),
    )
    assert verified.ok and verified.total
    ratio = parse(store, "x/x")
    common = apply_rule(store, ratio, "cancel_common")
    assert common is not None and store.render(common.result) == "1" and common.guards


def test_shuffled_macro_control_invalidates_rule_order():
    from blackstar.skills.experiments import shuffled_macros
    from blackstar.skills.macro import Macro

    macro = Macro(
        name="m_demo",
        rules=("differentiate", "arith"),
        support_groups=1,
        support_tasks=2,
        occurrences=2,
        validated_occurrences=2,
        validation_ok=True,
    )
    (control,) = shuffled_macros((macro,))
    assert control.name == "s_m_demo"
    assert control.rules == ("arith", "differentiate")
    assert control.validation_ok is False
    assert control.support_tasks == macro.support_tasks
