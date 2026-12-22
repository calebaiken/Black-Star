import numpy as np
import pytest

from blackstar.composition.algebra_infer import PROBES, _record, fixed
from blackstar.composition.algebra_score import _fields, _grade
from blackstar.composition.analysis import paired
from blackstar.composition.design import Study
from blackstar.composition.score import Locked, analyze, score
from blackstar.composition.train import Run, seal, sweep
from blackstar.geometry.records import read


def test_joint_success_can_be_stricter_than_derivative():
    row = Study("algebra").data("smoke", "test")["algebra"]["layout"][0]
    view = row["views"][0]
    correct = fixed([view["prompt"]])["exact"][0]
    assert _fields(row, view, correct)["joint"]
    correct["fields"]["offset"] = "0"
    assert not _fields(row, view, correct)["joint"]
    assert _grade(row, view, correct)[0] == "equivalent"
    assert _grade(row, view, _record(""))[0] == "malformed"
    assert _grade(row, view, _record(status="invalid_bytes"))[0] == "invalid_bytes"
    assert _grade(row, view, _record("x/0"))[0] == "unsupported_answer"
    assert _grade(row, view, _record("0"))[0] == "wrong"
    tools = fixed(PROBES)
    for predictions in tools.values():
        assert [p["status"] for p in predictions[:10]] == ["malformed"] * 4 + [
            "unsupported"
        ] * 6
    assert tools["exact"][-1]["status"] == "unsupported_template"
    assert tools["symbolic"][-1]["text"] == "2*x"


def test_paired_crossing_with_reference_draws():
    config = {"seed": 37, "draws": 200}
    rng = np.random.default_rng(37)
    z = np.arange(24).reshape(3, 4, 2) ** 2
    report = paired(z, [1, 3, 4], config, higher=True)
    counts = [rng.multinomial(n, [1 / n] * n, 200) for n in z.shape]
    index = [np.arange(n) for n in z.shape]
    scores = [
        z[np.ix_(*(np.repeat(i, c) for i, c in zip(index, record, strict=True)))].mean()
        for record in zip(*counts, strict=True)
    ]
    assert report["mean"] == pytest.approx(z.mean())
    assert report["supported"] is True
    assert report["interval"] == pytest.approx(np.percentile(scores, [2.5, 97.5]))
    stable = np.array([[1, 4, 4], [1, 4, 4]])
    confirm = paired(stable, [2, 5], config, higher=False, strata=[0, 1, 1])
    assert confirm["interval"] == pytest.approx([3, 3])
    assert not confirm["supported"]
    with pytest.raises(ValueError, match="missing"):
        paired([[1, np.nan]], [1], config, higher=False)


def test_roundtrip_scoring_and_publication(tmp_path):
    run = Run(Study("algebra"), "smoke")
    fits, lock, raw, tables = (tmp_path / k for k in ("training", "lock", "raw", "tables"))
    sweep(run, fits)
    seal(run, fits, lock)
    frozen = Locked(run, fits, lock)
    score(frozen, raw)
    report = analyze(run, raw, lock, tables)
    assert (report["groups"], report["views"]) == (17, 51)
    assert (report["derivative_outputs"], report["primitive_outputs"]) == (2040, 19968)
    assert len(report["primary"]) == 9
    assert all(r["interval"] is None for r in report["primary"].values())
    counts = read(tables / "outcomes.json.gz")
    assert sum(sum(row[-1].values()) for row in counts) == report["derivative_outputs"]
    assert all(set(row[-1]) == {"equivalent"} for row in counts if row[0] == "tools")
    with pytest.raises(FileExistsError):
        score(frozen, raw)
    with pytest.raises(ValueError, match="finished"):
        score(frozen, raw, resume=True)
    with (raw / "tools.json.gz").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="changed inference"):
        analyze(run, raw, lock, tmp_path / "changed")
    with (fits / "tree_shuffle-399" / "step_3.pt").open("ab") as file:
        file.write(b"changed")
    with pytest.raises(ValueError, match="checkpoint drift"):
        Locked(run, fits, lock)
