"""Known-noise graph confidence sets and their explicit non-identifiabilities."""

import numpy as np
import pytest
import torch
from scipy.optimize import nnls

from blackstar.autonomy.compatibility import FAMILIES, confidence, observe, residuals
from blackstar.autonomy.fields import Episode


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_cone_minima_match_independent_nonnegative_solver(rank):
    rng = np.random.default_rng(1490)
    for _ in range(12):
        x = rng.normal(size=(18, rank)) @ rng.normal(size=(rank, 3))
        y = rng.normal(size=18)
        q, r = np.linalg.qr(x, mode="reduced")
        got = residuals(r, q.T @ y)
        a, b, c = r.T
        for value, design in zip(
            got, [a[:, None], np.stack([-a, b], 1), -a[:, None], -c[:, None]], strict=True
        ):
            _, gap = nnls(design, q.T @ y)
            np.testing.assert_allclose(value, gap, atol=1e-10, rtol=1e-10)


def test_ambiguity_is_real_even_with_complete_dictionary_rank():
    x = np.eye(8, 3)[None, :, :]
    for theta, wanted in [
        ([1.0, 0.0, 0.0], {"pull"}),
        ([-1.0, 0.0, 0.0], {"push", "core"}),
        ([-1.0, 1.0, 0.0], {"core"}),
        ([0.0, 0.0, -1.0], {"screened"}),
        ([0.0, 0.0, 0.0], set(FAMILIES)),
        ([0.0, 0.0, 1.0], set()),
    ]:
        item = confidence(x, x @ np.array(theta), 0.0)[0]
        assert item.rank == 3 and set(item.families) == wanted
    # At one length, a positive constant and a repulsive core can agree.
    rank_one = np.ones_like(x)
    item = confidence(rank_one, np.ones((1, 8)), 0.0)[0]
    assert item.rank == 1 and item.disposition == "ambiguous"
    assert set(item.families) == {"pull", "core"}


def test_sign_and_misspecification_are_separate_from_sampling_noise():
    x = np.eye(12, 3)[None, :, :]
    y = x[..., 0].copy()
    y[0, -1] = 0.02
    assert confidence(x, y, 0.01)[0].families == ("pull",)
    assert confidence(x, y, 0.0)[0].disposition == "outside"
    y[0, -1] = 0.5
    assert confidence(x, y, 0.01)[0].disposition == "outside"
    for wrong in (-1.0, True, np.inf, np.nan):
        with pytest.raises(ValueError):
            confidence(x, y, wrong)
    with pytest.raises(ValueError):
        confidence(x.astype(np.float32), y, 0.0)


def test_known_gaussian_coverage_sanity():
    rng = np.random.default_rng(7036)
    x = rng.normal(size=(600, 15, 3))
    y = x @ np.array([-0.12, 0.27, 0.0]) + rng.normal(0, 0.01, size=x.shape[:2])
    retained = sum("core" in c.families for c in confidence(x, y, 0.01))
    # Coarse deterministic regression of the known-sigma experiment.
    assert 0.90 < retained / len(x) < 1


def test_only_observed_prefix_and_graph_are_used():
    h = torch.zeros(1, 3, 2, 6, dtype=torch.float64)
    h[:, :, 1, 0] = 1
    h[:, :, 0, 4] = 1
    h[:, :, 1, 4] = -1
    x = Episode(h, torch.empty(0), torch.ones(1, 2, 2, dtype=h.dtype))
    first = observe(x, 1, 0.0)
    h[:, 1:] = torch.nan
    assert observe(x, 1, 0.0) == first
    with pytest.raises(ValueError):
        observe(x, 2, 0.0)
    with pytest.raises(ValueError):
        observe(x, 4, 0.0)
