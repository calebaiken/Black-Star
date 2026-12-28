"""Audit invariants independent of any particular trainable task."""

import pytest

from blackstar.autonomy.design import Study, epochs, matched
from blackstar.autonomy.evidence import collapse, compare
from blackstar.autonomy.run import stable, stage_directory


def test_immutable_stages(tmp_path):
    target = tmp_path / "stage"
    with pytest.raises(RuntimeError), stage_directory(target) as folder:
        folder.mkdir()
        raise RuntimeError
    assert not target.exists()
    with stage_directory(target) as folder:
        folder.mkdir()
        (folder / "proof").write_text("first", encoding="utf8")
    with pytest.raises(FileExistsError), stage_directory(target):
        pass
    assert (target / "proof").read_text(encoding="utf8") == "first"
    with pytest.raises(ValueError):
        Study("..", tmp_path)


def test_initialization_and_banks():
    assert sorted(i for row in epochs(16, 4, 4, 500) for i in row) == list(range(16))
    with pytest.raises(ValueError):
        epochs(15, 4, 4, 500)
    records = [{"name": a, "seed": 1, "id": 1} for a in ("a", "b")]
    matched(records, ("a", "b"), ("id",))
    with pytest.raises(ValueError):
        matched(records, ("a", "c"), ("id",))
    with pytest.raises(ValueError):
        matched(records, ("a", "b"), ("name",))
    record = {"peak_bytes": 123, "checkpoints": {"last": {"step": 9, "weights_sha256": "a"}}}
    assert stable([record]) == stable([{**record, "peak_bytes": 456}])
    assert stable([record]) != stable([{**record, "optimizer_sha256": "changed"}])


def _rows():
    return [
        {"panel": "p", "arm": a, "seed": s, "group": g, "metrics": {"ok": s != 0 and g == "a"}}
        for a, s in (("learned", 4), ("learned", 7), ("exact", 0))
        for g in ("a", "a", "a", "b")
    ]


def _paired(rows):
    return compare(
        collapse(rows), [4, 7], {"seed": 97, "draws": 4000}, "p", "learned", "exact", "ok", True
    )


def test_dependent_views_cannot_add_weight():
    out = _paired(_rows())
    assert out["mean"] == 0.5 and out["shape"] == [2, 2]
    assert out["interval"] == [0, 1] and not out["supported"]


@pytest.mark.parametrize("error", ["view", "missing", "stratum", "nan", "wrong_group"])
def test_unmatched_and_missing_endpoint_rejected(error):
    rows = _rows()
    if error == "view":
        rows.pop(0)
    if error == "stratum":
        rows[1]["stratum"] = "different"
    if error == "wrong_group":
        rows[3]["group"] = "duplicate"
    if error in ("missing", "nan"):
        rows[0]["metrics"]["ok"] = None if error == "missing" else float("nan")
    with pytest.raises(ValueError):
        _paired(rows)
