"""Post-fit counterexamples. These do not replace predictions in any recorded score."""

from blackstar.autonomy.calculus import propose, request, structural
from blackstar.generalization.interfaces import Query, check, derivative_claim
from blackstar.sentinel_v3 import Context, Outcome, Step, verify_step


def test_large_form_abstains_but_a_separate_local_certificate_is_possible():
    # The original input reaches (1 + 2^4)^3 syntactic terms before simplification.
    term = "(x-4*x)**4*x"
    equivalent = "81*x**5"
    answer = "7971615*x**14+590490*x**9+10935*x**4"
    ctx = Context(symbols={"x": "1"})

    def derivative(inner, candidate):
        return check(derivative_claim(Query(f"diff (3+({inner}))**3", "real"), candidate))

    original = derivative(term, answer)
    assert original.outcome == Outcome.UNSUPPORTED and "budget" in original.detail
    # Congruence under the same polynomial context is a supplied mathematical step.
    claim = verify_step(Step(term, equivalent, "identity", "polynomial identity"), ctx)
    assert claim.outcome == Outcome.VERIFIED and not claim.obligations
    assert derivative(equivalent, answer).outcome == Outcome.VERIFIED
    assert derivative(equivalent, answer + "+1").outcome == Outcome.CONTRADICTED
    assert (
        verify_step(Step(term, "80*x**5", "identity", "corrupt coefficient"), ctx).outcome
        == Outcome.CONTRADICTED
    )


def test_compound_constant_does_not_activate_both_edges_of_subtraction():
    expr = "(9-7)-(((3+x)*x**2)*((10*x+x*x)**2))"
    decisions = structural(request(expr).expression)
    assert decisions[0] == [0, 2, 0, 1]
    valid = propose(expr, "real", decisions)
    assert valid["status"] == "decoded"
    assert (
        check(derivative_claim(Query("diff " + expr, "real"), valid["answer"])).outcome
        == Outcome.VERIFIED
    )
    decisions[0][0] = 1
    assert propose(expr, "real", decisions)["status"] == "abstain"


def test_distinguishing_force_response_ignores_shared_bias():
    import numpy as np
    import pytest

    from examples.contrast_autonomy_twins import split

    f = np.array([[[3.0, -1.0], [7.0, 1.0]]])
    constant = np.ones_like(f)
    tied = split(f, constant)
    assert tied["skill"] == tied["gain"] == 0
    assert tied["total"] == tied["common"] + tied["floor"]
    assert tied["closure"] == 0
    for bias in (0.0, 3.0):
        faithful = split(f, f + bias)
        assert faithful["skill"] == faithful["gain"] == 1
        assert faithful["total"] == faithful["common"] == bias**2
    reversed_law = split(f, f[:, ::-1])
    assert reversed_law["gain"] == -1 and reversed_law["skill"] == -3
    with pytest.raises(ValueError):
        split(f, f[:, :1])


def test_smaller_amplitude_can_lower_mse_with_the_wrong_phase():
    import numpy as np
    import pytest

    from examples.contrast_autonomy_amplitude import split

    y = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    start = y[:, 0]
    for fraction in (0.25, 1.0):
        result = split(-fraction * y, y, start)
        assert result["closure"] == 0
        assert result["radial"] == (1 - fraction) ** 2
        assert result["angular"] == 4 * fraction
        assert result["mse"] == (1 + fraction) ** 2
        assert result["restored_mse"] == 4.0
        assert result["zero_beats"] == result["half_beats"] == 1.0
    lost = split(0 * y, y, start)
    assert lost["unresolved"] == lost["restored_mse"] == 1
    correct = split(y, y, start)
    assert correct["alignment"] == 1 and correct["mse"] == correct["angular"] == 0
    with pytest.raises(ValueError):
        split(y, 0 * y, start)


def test_projecting_free_space_motion_already_turns_on_the_sphere():
    import math

    import torch

    from examples.contrast_autonomy_projection import project_path, scalar

    initial = torch.tensor(
        [[2.0, 0.0, 0.0, 0.0, 3.0, 0.0], [2.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float64
    )
    for keep in (False, True):
        path = project_path(initial, 2.0, 1.0, 16, keep)
        torch.testing.assert_close(
            path, torch.tensor(scalar(initial.numpy(), 2.0, 1.0, 16, keep))
        )
        assert path[0, 1, 0] < 2.0 and path[0, 1, 3] < 0.0
        predicted = 3.0 if keep else 1 / math.sqrt(1 / 9 + 1 / 64)
        assert abs(float(path[0, -1, 3:].norm()) - predicted) < 1e-13
        assert torch.equal(path[1], initial[1].expand_as(path[1]))


def test_equivalent_derivative_does_not_verify_the_computational_path():
    from examples.diagnose_autonomy_plans import classify

    text = "(4+2)*x"
    item = {"text": text, "domain": "real"}
    steps = structural(request(text).expression)
    label = {"program": steps, "answer": "6", "target": [["0", "6"]]}
    alternative = [steps[0], [0, 1, 0, 0]]
    counts = classify(item, label, propose(**item, program=alternative))
    assert counts["verified"] == counts["masked"] == counts["inactive_only"] == 1
    assert counts["wrong_program"] == counts["inner"] == 1
    dropped = [[0, 3, 0, 0], steps[1]]
    error = classify(item, label, propose(**item, program=dropped))
    assert error["propagated"] == error["lost_edge"] == 1 and not error["verified"]


def test_pooled_expansion_conflict_can_allow_an_exact_answer_or_preclude_it():
    from blackstar.autonomy.calculus import execute
    from examples.bound_autonomy_pool import ceiling

    for expr, recoverable in (
        ("((x+x)*(x*x)**3)-x**3", True),
        ("((x+x**3)*8)*(x-7*x)**2", False),
    ):
        query = request(expr)
        plan = structural(query.expression)
        ok, conflicts = ceiling(query, plan, execute(query, plan))
        assert "**" in conflicts["address"]
        assert not ok["joint"] and ok["equivalent"] == recoverable


def test_pool_bound_keeps_every_attainable_polynomial_even_with_stops():
    import itertools

    from blackstar.autonomy.calculus import execute, operators
    from blackstar.composition.expressions import Invalid
    from examples.bound_autonomy_pool import collisions, possibilities

    # Exhaust all 40 x 40 label combinations, including illegal moves.
    labels = [list(bits) for bits in itertools.product(range(2), range(5), range(2), range(2))]
    for expr, domain in (
        ("(2*3)*x", "real"),
        ("(x**2)**3", "real"),
        ("((x-2)**2)/x", "nonzero"),
    ):
        query = request(expr, domain)
        nodes = [node for *_, node in operators(query.expression)]
        complete = set()
        for pair in itertools.product(labels, repeat=2):
            if any(collisions(nodes, pair).values()):
                continue
            try:
                complete.add(frozenset(execute(query, list(pair)).items()))
            except Invalid:
                pass
        minimal = {frozenset(execute(query, p).items()) for p in possibilities(nodes)}
        assert minimal and minimal == complete
