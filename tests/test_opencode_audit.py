"""Adversarial controls for totality, replay authority and paired measurement."""

import json
from dataclasses import replace
from fractions import Fraction

import psutil
import pytest

from blackstar.mir import Assumptions, Guard, Store, equivalence, guard_implied, parse
from blackstar.mir.guards import guard_status_at, to_sympy
from blackstar.skills import experiments as exp
from blackstar.skills.benchmark import paired_stats, predict_logistic
from blackstar.skills.engine import Engine
from blackstar.skills.memory import StructuralMemory
from blackstar.skills.verify import ProofStep, verify_trace


def test_sign_cancellation_does_not_discharge_domain():
    s = Store()
    a = Assumptions(positive=frozenset({"x", "y"}))
    assert not guard_implied(s, Guard(">=0", parse(s, "x-y")), a)
    assert not guard_implied(s, Guard("!=0", parse(s, "x-y+1")), a)
    assert equivalence(s, parse(s, "(x-y+1)/(x-y+1)"), s.num(1), a).status == "conditional"
    assert guard_status_at(s, Guard(">=0", parse(s, "-exp(-100)")), {}, {}) is None
    assert guard_implied(s, Guard(">0", parse(s, "x+y")), a)


def test_round_trip_precedence():
    s = Store()
    half = s.num(Fraction(1, 2))
    for nid, expected in [
        (s.pow(s.num(-2), 2), 4),
        (s.div(s.num(1), half), 2),
        (s.pow(half, 2), Fraction(1, 4)),
    ]:
        assert parse(s, s.render(nid)) == nid
        assert to_sympy(s, parse(s, s.render(nid))) == expected


def test_witness_grid_includes_positive_leading_coordinate():
    s = Store()
    a = Assumptions(positive=frozenset({"a"}))
    r = equivalence(s, parse(s, "a*b*c*d*e"), s.num(0), a)
    assert r.status == "refuted"


def test_replay_binds_operations_and_domain():
    step = ProofStep("substitute", "x+x1", "2+x1", target="x", replacement="2")
    assert not verify_trace(step.before, step.after, [step]).ok
    assert not verify_trace(step.before, step.after, [step], substitutions=(("x", "3"),)).ok
    assert verify_trace(step.before, step.after, [step], substitutions=(("x", "2"),)).total
    derivative = ProofStep("differentiate", "x", "0", var="y")
    assert not verify_trace("x", "0", [derivative], variable="x").ok
    assert not verify_trace("x", "x", [], variable="x").ok
    assert not verify_trace("x", "x", [ProofStep("arith", "x", "x", guards=("x-x",))]).ok
    bad = ProofStep("substitute", "1/x", "1/1", target="x", replacement="1")
    assert not verify_trace("1/x", "1/1", [bad], substitutions=(("x", "1"),)).ok


def test_checkpoint_detects_corruption_and_stale_code(tmp_path):
    path = tmp_path / "cache.json"
    meta = {"source_sha256": "v1"}
    assert exp.compute_or_load(path, meta, lambda: [1]) == ([1], False)
    assert exp.compute_or_load(path, meta, lambda: [2]) == ([1], True)
    data = json.loads(path.read_text())
    data["payload"] = [42]
    path.write_text(json.dumps(data))
    assert exp.compute_or_load(path, meta, lambda: [3]) == ([3], False)
    assert exp.compute_or_load(path, {"source_sha256": "v2"}, lambda: [4]) == ([4], False)


def test_locked_inputs_and_output_safety(tmp_path):
    fake = tmp_path / "tasks.json"
    fake.write_text("{}")
    with pytest.raises(ValueError, match="commitment"):
        exp.main(["--stage", "confirm", "--frozen", str(fake)])
    (tmp_path / "results.json").touch()
    with pytest.raises(FileExistsError):
        exp.run_pipeline(exp.load_config(), [], tmp_path, "", exp.ResourceGuard())


def test_guard_cannot_report_missing_measurements_as_zero(monkeypatch):
    with pytest.raises(ValueError):
        exp.ResourceGuard(2600)

    def denied():
        raise psutil.AccessDenied()

    monkeypatch.setattr(psutil, "Process", denied)
    with pytest.raises(psutil.AccessDenied):
        exp.ResourceGuard().check()
    guard = exp.ResourceGuard()
    monkeypatch.setattr(guard, "rss_mib", lambda: 2401)
    with pytest.raises(MemoryError):
        guard.check()


def test_rejection_requires_a_mathematical_failure():
    error = verify_trace("(", "1", [])
    with pytest.raises(RuntimeError):
        exp._rejected(error, "step_invalid")
    assert exp._rejected(verify_trace("x", "x+1", []), "conclusion_invalid")


def test_paired_denominators_and_gate_dimensions():
    a = {"task_id": "a", "solved": True}
    b = {"task_id": "b", "solved": False}
    for x, y in [([], []), ([a], [b]), ([a, a], [a]), ([a], [a, b])]:
        with pytest.raises(ValueError):
            paired_stats(x, y)
    assert paired_stats([a, b], [b, a])["ci95"] == [0, 0]
    with pytest.raises(ValueError):
        predict_logistic([1, 2], [1, 2])


def test_frozen_overlap_and_memory_exclusions():
    tasks, _ = exp.load_tasks(exp.RESULTS / "frozen_tasks_confirm.json")
    splits = exp.tasks_by_split(tasks)
    assert {k: len(v) for k, v in splits.items()} == {
        "train": 64,
        "dev": 21,
        "test": 40,
        "physics": 33,
    }
    overlap = exp.training_overlap(splits)
    assert len(overlap["exact"]["test"]) == 3
    assert {i for i in overlap["template"]["test"] if "scaled_three" in i} == {
        f"test-substitute_conserve-scaled_three-{i:03d}" for i in range(4)
    }
    a, b = splits["train"][:2]
    with pytest.raises(ValueError):
        exp.tasks_by_split([a, a])
    with pytest.raises(ValueError):
        exp.tasks_by_split([a, replace(b, split="test")])
    memory = StructuralMemory()
    memory.add(a, ("arith",))
    memory.add(b, ("expand",))
    assert memory.shuffled(1).plans(a) == ()
    result = Engine().solve(a)
    assert result.goal_checks > 0 and result.cpu_s > 0
    assert (
        result.solved and result.replay_calls == 1 and result.replay_steps == result.prim_steps
    )
    named = Engine(macros=("m_factor_common_collect_terms",)).solve(a)
    assert named.solved and named.macro_applications == 1


def test_worker_failure_timeout_and_memory():
    import sys

    from scripts.run_opencode import supervise

    assert supervise([sys.executable, "-c", "raise SystemExit(7)"]) == 7
    sleeper = [sys.executable, "-c", "import time; time.sleep(10)"]
    with pytest.raises(TimeoutError):
        supervise(sleeper, timeout=0.1)
    with pytest.raises(MemoryError):
        supervise(sleeper, limit_mib=0.01)


def test_witness_covers_symbols_eliminated_by_cancellation():
    s = Store()
    result = equivalence(s, s.num(0), s.num(987654321), Assumptions(excluded=frozenset({"w"})))
    assert result.status == "refuted"
    assert Fraction(result.counterexample["w"]) != 0


def test_folded_literal_and_division_are_different_structural_goals():
    from blackstar.mir import MIRError
    from blackstar.skills.tasks import materialize_task

    s = Store()
    assert parse(s, "1/2") != s.num(Fraction(1, 2))
    with pytest.raises(MIRError):
        parse(s, "Rational(1,0)")
    task = materialize_task("fold", "g", "f", "s", "test", "algebra", "1/2+x", ("arith",))
    result = Engine().solve(task)
    assert result.solved and result.trace_rules == ("arith",)
