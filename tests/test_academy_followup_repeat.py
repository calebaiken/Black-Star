"""A regrade, a replay from archived tensors and a refit have different provenance."""

import copy

import pytest

from blackstar.academy_ii.followup import repeat
from blackstar.academy_ii.report import compress
from blackstar.generalization.partition import sha, write


def study(folder, *, refit=False, changed=False):
    folder.mkdir()
    weights = {"file_sha256": "best", "weights_sha256": "tensor"}
    fit = {
        "meta": {"task": {"initial_sha256": "init"}},
        "history_sha256": "changed" if changed else "original",
        "lr_sha256": "rates",
        "exposure_sha256": "examples",
        "supervised_tokens": 42,
        "checkpoints": {
            "best": weights,
            "last": {
                "weights_sha256": "different" if changed else "tensor",
                "file_sha256": "repeat" if refit else "first",
            },
        },
    }
    audit = {
        "fits_sha256": sha({"model": fit}),
        "sweep": {"fits": 1},
        "actual_updates": 1,
        "training_seconds": 2.5 if refit else 2.7,
        "peak_process_bytes": 900,
        "linear_control": {"weights": [0, 1, 0, -1]},
    }
    summary = {
        "inventory": {"groups": 1},
        "commitment_sha256": "same",
        "scores_sha256": "changed" if changed else "original",
        "estimates": {},
        "differences": {},
        "primary": {},
    }
    compress(
        folder / "diagnostics.json.gz",
        {
            "study_sha256": sha(audit),
            "panels": {"A": {"scores_sha256": summary["scores_sha256"]}},
        },
    )
    write(folder / "A/predictions.json", {"files": {"raw": "changed" if changed else "same"}})
    return audit, {"model": fit}, {"A": (summary, {})}


@pytest.mark.parametrize("changed", (False, True))
def test_disclose_different_files_weights_and_measurements(tmp_path, monkeypatch, changed):
    original, second = tmp_path / "original", tmp_path / "second"
    records = {
        original: study(original),
        second: study(second, refit=True, changed=changed),
    }
    monkeypatch.setattr(repeat, "inspect", records.__getitem__)
    out = tmp_path / "result.json"
    with pytest.raises(ValueError, match="different fitted"):
        repeat.compare_predictions(second, out, original)
    result = repeat.compare_predictions(second, out, original, refit=True)
    comparison = result["comparison"]
    assert comparison["best_file_sha256"]["identical"] == 1
    assert comparison["last_file_sha256"]["identical"] == 0
    assert comparison["last_weights_sha256"]["identical"] == int(not changed)
    assert comparison["history_sha256"]["changed"] == (["model"] if changed else [])
    assert result["same_diagnostics"] == (not changed)
    assert result["panels"]["A"]["identical"]["scores_sha256"] == (not changed)
    assert result["panels"]["A"]["logs"]["identical"] == int(not changed)
    with pytest.raises(FileExistsError):
        repeat.compare_predictions(second, out, original, refit=True)
    first, _, panels = records[original]
    with pytest.raises(ValueError, match="diagnostics"):
        repeat.diagnostic_content(second, first, panels)


def test_same_records_are_not_a_refit(tmp_path, monkeypatch):
    original, copy_folder = tmp_path / "original", tmp_path / "copy"
    records = {p: study(p) for p in (original, copy_folder)}
    monkeypatch.setattr(repeat, "inspect", records.__getitem__)
    path = tmp_path / "result.json"
    with pytest.raises(ValueError, match="separate"):
        repeat.compare_predictions(original, path, original)
    with pytest.raises(ValueError, match="same fit"):
        repeat.compare_predictions(copy_folder, path, original, refit=True)
    result = repeat.compare_predictions(copy_folder, path, original)
    assert result["panels"]["A"]["logs"] == {"n": 1, "identical": 1, "changed": []}
    assert "comparison" not in result
    original_audit, _, panels = records[original]
    changed = copy.deepcopy(panels)
    changed["A"][0]["scores_sha256"] = "another study"
    with pytest.raises(ValueError, match="diagnostics"):
        repeat.diagnostic_content(original, original_audit, changed)
