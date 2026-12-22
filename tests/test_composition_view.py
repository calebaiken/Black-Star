"""Check the offline viewer's data contract without adding a browser dependency."""

import base64
import json
import struct

import pytest

from examples.explore_composition import export, select_paths, validate


def test_offline_overview_exports_both_stages_and_never_overwrites(tmp_path):
    output = tmp_path / "evidence.html"
    export(output)
    page = output.read_text(encoding="utf-8")
    assert "__COMPOSITION_DATA__" not in page and "<script src" not in page
    records = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    assert records["rollouts"] == {}
    rows = records["contrasts"]
    assert len(rows) == len({(r["stage"], r["id"]) for r in rows}) == 68
    assert {r["stage"] for r in rows} == {"pilot", "confirm"}
    with pytest.raises(FileExistsError):
        export(output)


@pytest.mark.parametrize("graph", [True, False])
def test_sample_indices_use_first_phase_or_first_per_graph_stratum(graph):
    shapes = [(12, 81, 4 * k) for k in range(3, 7)] if graph else [(96, 193, 2)]
    blocks = [
        {"shape": [b, t, d], "f64": base64.b64encode(bytes(8 * b * t * d)).decode()}
        for b, t, d in shapes
    ]
    indices = [i for i, _, _ in select_paths(blocks, graph)]
    expected = [i for i in range(48) if i % 12 < 4] if graph else list(range(0, 96, 4))
    assert indices == expected
    blocks[-1]["f64"] = ""
    with pytest.raises(ValueError, match="truncated"):
        list(select_paths(blocks, graph))


def test_rollout_errors_exclude_common_initial_condition():
    truth = struct.pack("<4d", 91, 7, 3, 4)
    estimate = struct.pack("<4d", 91, 7, 3, 3)
    validate(truth, estimate, 2, 0.2)
    with pytest.raises(ValueError, match="error"):
        validate(truth, estimate, 2, 0.1)
    with pytest.raises(ValueError, match="starting"):
        validate(truth, struct.pack("<4d", 90, 7, 3, 3), 2, 0.2)
