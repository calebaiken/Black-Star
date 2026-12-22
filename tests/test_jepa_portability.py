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


def test_portability_record_counts_changes_even_with_perfect_answer_agreement():
    from pathlib import Path

    from blackstar.generalization.partition import sha
    from blackstar.geometry.records import read

    info = read(Path("PROJECT_STATE.json"))["experiments"]["jepa-1"]["exploratory"][
        "cpu_kernels"
    ]
    records = read(Path(info["observations"]))
    trusted = read(Path("results/jepa/deployment.json"))
    assert records.keys() == info["exact_models"].keys() == {"native", "avx2", "default"}
    for mode, audit in records.items():
        assert audit["threads"] == 1 and audit["manifest_sha256"] == sha(trusted)
        assert audit["models"].keys() == trusted.keys()
        rows = []
        for study, results in audit["models"].items():
            assert results.keys() == trusted[study].keys()
            for job, row in results.items():
                prior = trusted[study][job]
                assert row["panels"] == prior["panels"]
                assert row["exact"] == (
                    row["output_sha256"] == prior["predictions_without_head_sha256"]
                )
                rows.append(row)
        assert sum(row["panels"] for row in rows) == 135
        assert (
            sum(row["answers"] for row in rows) == info["unchanged_answer_records_per_setting"]
        )
        assert sum(row["changed_answers"] for row in rows) == 0
        assert sum(row["exact"] for row in rows) == info["exact_models"][mode]
        paths = [row["numeric"]["path"] for row in rows if "path" in row["numeric"]]
        assert sum(r["count"] for r in paths) == 5_093_120
        assert sum(r["unequal"] for r in paths) == (722_794 if mode == "default" else 0)
