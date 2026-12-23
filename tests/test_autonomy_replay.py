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


def test_frozen_public_records_and_all_registered_effects(tmp_path):
    from blackstar.autonomy.design import ARCHIVE
    from examples.review_autonomy import review
    from examples.summarize_autonomy import build

    data = read(ARCHIVE / "first.json")
    current = review()
    assert data.keys() == current.keys()
    for key, row in current.items():
        # Full proof replay is separate. Keep CI independent of any local sweep.
        assert {
            k: v
            for k, v in data[key].items()
            if k not in {"verified_unique_proofs", "rechecked_steps"}
        } == row
    directory = tmp_path / "summary"
    totals = build(directory)
    assert totals["fits"] == 456 and totals["updates"] == 136800
    assert totals["restarts"] == 114 and totals["checkpoints"] == 1048
    assert totals["prediction_jobs"] == 580 and totals["comparisons"] == 4726
    assert all(sum(x.values()) == 72 for x in totals["primary"].values())
    for name in (
        "totals.json",
        "compute.csv",
        "budgets.csv",
        "primary.csv",
        "primary.md",
        "signals.csv",
    ):
        assert (directory / name).read_text(encoding="utf8") == (
            ARCHIVE / "overview" / name
        ).read_text(encoding="utf8")


def test_figures_are_derived_from_the_bundled_evidence(tmp_path):
    import xml.etree.ElementTree as ET

    from blackstar.autonomy.design import ARCHIVE
    from examples.autonomy_figures import FIGURES, build

    destination = tmp_path / "figures"
    build(destination)
    for name in FIGURES:
        path = destination / f"{name}.svg"
        assert path.read_text(encoding="utf8") == (ARCHIVE / "figures" / path.name).read_text(
            encoding="utf8"
        )
        svg = ET.parse(path).getroot()
        assert svg.attrib["role"] == "img" and svg.findtext("{*}desc")
        assert not svg.findall(".//{*}script")
