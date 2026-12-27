from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest
import torch

from blackstar.conjecture.domains import Field, Observation, coefficients, grammar, partitions
from blackstar.conjecture.ir import Candidate, Equality, Parts, scalar, tree_stats
from blackstar.conjecture.model import (
    ARMS,
    DEFAULT_WEIGHTS,
    Proposer,
    construct,
    hard_negative,
    losses,
    numeric_features,
    tokens,
)
from blackstar.conjecture.search import algebraic, consistency, features, proposals, weighted
from blackstar.conjecture.study import DESIGN, fit, freeze, load_fit
from blackstar.conjecture.verify import Status, scalar_equality, verify
from blackstar.geometry.records import read


def test_scalar_domains_binding_significant_order_and_exact_rationals():
    value = scalar("(x/a + 1/3)**2", ("x",), ("a",))
    assert value.evaluate({"x": 1, "a": 2}) == Fraction(25, 36)
    with pytest.raises(ZeroDivisionError):
        scalar("(x/x)**0").evaluate({"x": 0, "y": 1})
    assert (
        scalar_equality(Equality(scalar("x/x"), scalar("1"))).status
        == Status.symbolically_verified
    )
    assert (
        scalar_equality(Equality(scalar("1/(x-x)"), scalar("1"))).status == Status.domain_error
    )
    assert scalar("x+y").structure_id == scalar("y+x").structure_id
    assert scalar("x-y").structure_id != scalar("y-x").structure_id
    assert scalar("x/y").structure_id != scalar("y/x").structure_id
    assert scalar("x/x").structure_id != scalar("1").structure_id
    assert scalar("x*y").record() != scalar("y*x").record()
    assert tree_stats(scalar("x*y+y").numerator) == {
        "nodes": 5,
        "depth": 3,
        "operators": {"+": 1, "*": 1},
    }


@pytest.mark.parametrize(
    "source", ["x()", "x**-1", "x**25", "x[0]", "z**0", "__import__('os')", "x//2", "1.5"]
)
def test_scalar_rejects_unbound_or_unsupported_source(source):
    with pytest.raises((TypeError, ValueError)):
        scalar(source)


def test_partition_independent_count_and_late_disagreement():
    odd = Parts(1, 5, 2, (1,), cap=1)
    assert coefficients((odd,), 9).values == (1, 1, 0, 1, 1, 1, 1, 0, 1, 1)
    c = Candidate("A", (3, -9))
    assert c.statistics() == {"nodes": 11, "depth": 4, "operators": {"**": 2, "-": 2, "/": 1}}
    assert verify((Parts(3, 3, cap=2),), c).status == Status.symbolically_verified
    too_long = verify((Parts(2, 2, cap=24),), Candidate("A", (2,)))
    assert too_long.status == Status.refuted
    assert too_long.history[-1] == Status.independently_stress_tested
    assert too_long.novelty_review == "unreviewed"
    assert verify((odd,), c, 0).status == Status.timeout
    assert verify((odd,), "q+1").status == Status.invalid_expression


def test_nonlinear_rotation_and_dissipation():
    # Rotation speed is the squared radius. The unit circle remains a solution orbit.
    rotation = Field(((2, 1, -1), (0, 3, -1)), ((3, 0, 1), (1, 2, 1)))
    radial = Field(((1, 0, -1),), ((0, 1, -1),))
    h = Candidate("B", (1, 4))
    assert rotation.at(1, 0) == (0, 1)
    assert verify(rotation, h).status == Status.symbolically_verified
    assert verify(radial, h).status == Status.refuted
    assert verify(radial, Candidate("A", (2,))).status == Status.domain_error


def test_symbolic_grader_catches_polynomial_that_vanishes_on_stress_points():
    # x(x-1)(x+1)(x-3)(2x-1) vanishes at every numerical screening abscissa.
    field = Field(((5, 0, 2), (4, 0, -7), (3, 0, 1), (2, 0, 7), (1, 0, -3)), ())
    v = verify(field, Candidate("B", (1,)))
    assert v.status == Status.refuted and v.history[-1] == Status.independently_stress_tested


@pytest.mark.parametrize("domain", ["A", "B"])
def test_frozen_construction_splits_solvers_and_hard_negatives(domain):
    splits = partitions(domain)
    assert read(DESIGN) == freeze()
    cases = [case for rows in splits.values() for case in rows]
    assert len({c.key for c in cases}) == len({c.observation for c in cases}) == len(cases)
    assert all(len(c.truth.terms) == 2 for c in splits["train"])
    assert any(len(c.truth.terms) == 3 for c in splits["development"])
    for c in splits["development"]:
        assert verify(c.system, c.truth).status == Status.symbolically_verified
        assert verify(c.system, hard_negative(c.truth)).status == Status.refuted
        assert algebraic(c.observation)
        assert c.truth in set(grammar(domain))


def test_score_components_and_budgeted_construction():
    torch.set_num_threads(1)
    model = Proposer("B").eval()
    case = partitions("B")["smoke"][0]
    z = model.observation(numeric_features(case.observation.rows)[None])
    for sample in (False, True):
        cs, work = construct(model, z, width=3, sample=sample, seed=133)
        assert cs and work > len(cs) == len(set(cs))
        assert all(1 <= len(c.terms) <= 3 for c in cs)
    weights = replace(DEFAULT_WEIGHTS, gamma=1)
    rows, w = proposals(
        case.observation, "combined", "construct", 3, model, (), limit=3, w=weights
    )
    assert len(rows) == w["screened"] == 3 and w["pool"] == 0
    for i, name in enumerate(("alpha", "beta", "gamma", "delta", "epsilon")):
        weights = replace(DEFAULT_WEIGHTS, alpha=0, beta=0)
        assert weighted((1, 2, 3, 4, 5), replace(weights, **{name: 1})) == i + 1
    for c in grammar("B"):
        assert -features(c, 0, [])[1] == c.polynomial().size
    assert tokens([case.truth]).tolist() != tokens([case.truth], True).tolist()


def test_signed_features_trajectory_and_padding():
    positive = numeric_features(((0, 1, 2, -3),))
    negative = numeric_features(((0, -1, 2, -3),))
    assert positive.shape == negative.shape == (1536,)
    assert not positive.equal(negative)
    assert positive.reshape(128, 4, 3)[0, 0].tolist() == [0.0, 0.0, 1.0]
    assert positive.reshape(128, 4, 3)[1, 0].tolist() == [0.0, 0.0, 0.0]
    with pytest.raises(ValueError):
        Observation("A", ((1, 2),))


def test_short_prefix_and_noninteger_samples():
    assert consistency(Observation("A", ((1,),)), Candidate("A", (5, -12))) == 0
    table = Observation("B", ((0.5, -0.25, 1.0, 0.0),)).rows
    assert torch.equal(numeric_features(np.asarray(table)), numeric_features(table))
    assert torch.equal(numeric_features(torch.tensor(table)), numeric_features(table))
    assert numeric_features(((10**1000,),)).isfinite().all()
    assert numeric_features(((np.int64(-(2**63)),),)).isfinite().all()


@pytest.mark.parametrize("arm", ARMS)
def test_matched_gradients_and_checked_restore(arm, tmp_path):
    torch.set_num_threads(1)
    train = partitions("A")["train"][:8]
    path = tmp_path / "reader.pt"
    m, receipt = fit("A", arm, 17, train, 1, path)
    restored = load_fit(path)
    batch = torch.stack([numeric_features(c.observation.rows) for c in train])
    ids = tokens([c.truth for c in train])
    assert torch.equal(
        m.score(m.observation(batch), ids, arm),
        restored.score(restored.observation(batch), ids, arm),
    )
    loss = losses(m, batch, [c.truth for c in train], arm)
    loss.backward()
    assert m.observation[0].weight.grad.norm() > 0
    assert bool(m.predictor[0].weight.grad.norm()) == (arm in ("predictive", "combined"))
    assert bool(m.symbolic.embedding.weight.grad.norm()) == (arm != "observation")
    assert receipt["examples"] == 8
