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


def test_installed_replay_matches_every_first_output_and_supplemental_record():
    import hashlib

    from blackstar.autonomy.design import ARCHIVE
    from examples.summarize_autonomy import folder

    root = ARCHIVE / "replay"
    results = read(root / "portable.json")
    installation = read(root / "installed.json")
    replay = read(root / "training.json")
    observed = read(ARCHIVE / "overview/totals.json")
    restarts = read(root / "restarts.json")
    assert results["weights_zip_sha256"] == installation["packs"]["weights.zip"]["sha256"]
    assert (
        installation["example_sha256"]
        == hashlib.sha256((ARCHIVE / "height/example.json").read_bytes()).hexdigest()
    )
    assert (
        installation["new_prediction_jobs"] == results["matched"] == observed["prediction_jobs"]
    )
    assert len(results["panels"]) == 2 * (len(STUDIES) + 1)
    assert sum(r["matched"] for r in results["panels"].values()) == results["matched"]
    for k, row in results["panels"].items():
        study, stage = k.split("/")
        expected = read(folder(study, stage) / "analysis.json")
        assert row["outputs_sha256"] == expected["outputs_sha256"]
        if study == "height":
            record = installation["height"][stage]
            assert row["matched"] == record["jobs"]
            for field in (
                "effects_sha256",
                "outputs_sha256",
                "observations_sha256",
                "test_sha256",
            ):
                assert record[field] == expected[field]
        else:
            assert replay["results"][k]["outputs_sha256"] == row["outputs_sha256"]
    summary = replay["summary"]
    assert summary["repeat_restarts"] == 0 and summary["first_restarts"] == observed["restarts"]
    assert summary["fits"] == restarts["restarts"] == observed["fits"]
    assert summary["tensor_matches"] == observed["checkpoints"]
    assert (
        summary["file_matches"] + restarts["files"]["last_different"] == observed["checkpoints"]
    )
    details = read(root / "checks.json")
    assert details.keys() == recheck_autonomy.CHECKS.keys()
    assert sum(len(r["digests"]) for r in details.values()) == installation["post_fit_records"]
    for key, (script, path) in recheck_autonomy.CHECKS.items():
        assert details[key]["script"] == script
        assert details[key]["digests"] == recheck_autonomy.compare(
            ARCHIVE / path, ARCHIVE / path
        )


def test_project_index_agrees_with_source_inputs_outcomes_and_counts():
    from blackstar.autonomy.design import ARCHIVE
    from blackstar.generalization.partition import sha
    from examples.summarize_autonomy import contrasts, folder

    state = read(Path("PROJECT_STATE.json"))
    current = state["experiments"]["autonomy-1"]
    assert current["version"] == state["version"] == "0.5.0"
    branches = state["branches"]
    assert current["base"] == branches[branches["review_base"]]
    assert current["base"] == read(ARCHIVE / "chronology.json")["base"]
    assert current["jepa_default"] is False
    assert current["studies"].keys() == set(STUDIES) | {"height"}
    totals = read(Path(current["totals"]))
    for key in (
        "fits",
        "checkpoints",
        "updates",
        "presentations",
        "primary",
        "comparisons",
        "restarts",
        "prediction_jobs",
        "peak_bytes",
    ):
        assert totals[key] == current[key]
    fits = current["order_validation_fits"]
    measures = 0
    for study, spec in current["studies"].items():
        fits += spec["fits"]
        cfg = read(Path(spec["config"]))
        design = read(Path(spec["design"]))
        assert sha(cfg) == design["config_sha256"] and sha(design) == spec["design_sha256"]
        for stage, column in (("pilot", "pilot_seeds"), ("confirm", "confirmation_seeds")):
            assert cfg["stages"][stage]["seeds"] == spec[column]
        effects = list(contrasts(study, "confirm"))
        assert len(effects) == spec["primary"]
        measures += len(effects)
        assert sum(r["verdict"] == "supports" for r in effects) == spec["support"]
        assert Path(spec["confirmation"]) == folder(study, "confirm") / "means.csv"
    assert fits == current["fits"] and measures == 72
