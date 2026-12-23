"""Critical evidence and schedule invariants without launching scientific sweeps."""

import gzip
from pathlib import Path

import pytest

from blackstar.autonomy.design import STUDIES
from blackstar.geometry.records import read
from examples import recheck_autonomy, replay_autonomy, review_autonomy_height


def test_smoke_excludes_scientific_stages_and_full_sweep_forwards_recovery():
    smoke = list(replay_autonomy.commands(Path("runs/smoke")))
    assert len(smoke) == len(STUDIES) and all(cmd[-1] == "smoke" for cmd in smoke)
    with pytest.raises(ValueError):
        list(replay_autonomy.commands(Path("runs/incorrect"), strict=True))
    commands = list(
        replay_autonomy.commands(
            Path("runs/repeat"), full=True, resume=True, exercise=True, strict=True
        )
    )
    assert len(commands) == len(STUDIES) + 3
    assert sum(cmd[0] == "blackstar.autonomy.order" for cmd in commands) == 2
    assert all("--exercise-restart" in cmd for cmd in commands[:-1])
    assert commands[-1][0] == "examples.evaluate_autonomy_height"
    assert "--exercise-restart" not in commands[-1]
    assert all("--strict" in cmd and "--resume" in cmd for cmd in commands)
    assert replay_autonomy.environment()["OMP_NUM_THREADS"] == "1"


def test_identical_canonical_data_different_containers(tmp_path):
    a, b = tmp_path / "first", tmp_path / "repeat"
    for j, folder in enumerate((a, b)):
        folder.mkdir()
        (folder / "values.gz").write_bytes(gzip.compress(b"[1,2,3]", mtime=j))
        (folder / "cost.json").write_text(str(j))
        (folder / "scores.csv").write_bytes(b"a,b\r\n" if j else b"a,b\n")
    assert set(recheck_autonomy.compare(a, b)) == {"values.gz", "scores.csv"}
    (a / "values.gz").write_bytes(gzip.compress(b"[1,2]", mtime=0))
    with pytest.raises(ValueError):
        recheck_autonomy.compare(a, b)


def test_depth_controls_preserve_shared_weight_and_prediction_counts():
    old = read(Path("results/autonomy/height/checks.json"))
    for stage, n in (("pilot", 3), ("confirm", 5)):
        current = review_autonomy_height.review(stage)
        assert all(old[stage][k] == v for k, v in current.items())
        assert set(current["paired_digest_matches"].values()) == {n}
        assert current["tensor_digests"] == 3 * n
        assert current["jobs"] == 10 * n + 1
