"""An exact digest difference and a changed mathematical answer are distinct outcomes."""

from copy import deepcopy

import numpy as np
import pytest

from blackstar.composition.physics_data import encode_array
from examples.compare_jepa_outputs import discrepancy


def test_signed_zero_changes_the_digest_only():
    out = {"a": {"answers": [{"text": "x"}], "codes": {"current": encode_array([[0.0]])}}}
    prior = deepcopy(out)
    prior["a"]["codes"]["current"] = encode_array([[-0.0]])
    row = discrepancy(out, prior)
    assert not row["exact"]
    assert row["numeric"]["current"] == {"count": 1, "unequal": 0, "max_abs": 0.0}
    assert row["changed_answers"] == 0
    prior["a"]["answers"][0]["text"] = "-x"
    assert discrepancy(out, prior)["changed_answers"] == 1
    prior["a"]["answers"].append({})
    with pytest.raises(ValueError):
        discrepancy(out, prior)


def test_path_changes_keep_all_panels_and_reject_broadcasting():
    state = {
        "path": encode_array([[1.0, 2.0]]),
        "extra": {"stiffness_mae": [1.0]},
        "codes": {"current": encode_array([[3.0]])},
    }
    out = {"a": state, "b": deepcopy(state)}
    prior = deepcopy(out)
    prior["b"]["path"] = encode_array([[1.0, np.nextafter(2.0, 3.0)]])
    prior["a"]["extra"]["stiffness_mae"] = [2.0]
    result = discrepancy(out, prior)
    assert not result["exact"] and result["panels"] == 2
    assert result["numeric"]["path"] == {"count": 4, "unequal": 1, "max_abs": np.spacing(2.0)}
    assert result["numeric"]["stiffness_mae"]["max_abs"] == 1
    prior["a"]["extra"]["stiffness_mae"] = [float("nan")]
    with pytest.raises(ValueError, match="nonfinite"):
        discrepancy(out, prior)
    prior["a"]["extra"]["stiffness_mae"] = [1.0]
    prior["b"]["path"] = encode_array([[1.0]])
    with pytest.raises(ValueError, match="shape"):
        discrepancy(out, prior)
    with pytest.raises(ValueError, match="panel"):
        discrepancy(out, {"a": state})
