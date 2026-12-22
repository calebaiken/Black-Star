"""Full path on separate smoke groups. No scientific fits or holdouts in CI."""

import pytest

from blackstar.geometry.records import read
from blackstar.jepa.design import STUDIES, Study
from blackstar.jepa.score import Scoring
from examples.check_jepa_backbones import verify
from examples.compare_jepa_outputs import compare
from examples.export_jepa import export
from examples.replay_jepa import replay


@pytest.mark.parametrize("study", STUDIES)
def test_smoke_recovery_and_prediction_barrier(tmp_path, monkeypatch, study):
    output = tmp_path / "test"
    original = Scoring.infer
    data = Study.data
    hits = []

    def guard(self, stage, part):
        assert stage == "smoke" and part != "reference"
        return data(self, stage, part)

    def stop(self, locked, inputs, job):
        if hits:
            raise InterruptedError("power loss during inference")
        hits.append(job)
        return original(self, locked, inputs, job)

    with monkeypatch.context() as m:
        m.setattr(Study, "data", guard)
        m.setattr(Scoring, "infer", stop)
        with pytest.raises(InterruptedError):
            replay(output, study=study, exercise=True)
    path = output / study / "predictions-smoke" / (hits[0] + ".json.gz")
    previous = path.read_bytes()
    assert not (output / "complete.json").exists()
    with pytest.raises(ValueError, match="incompatible"):
        replay(output, study=study, resume=True)
    path.write_bytes(previous.replace(b"\x1f\x8b", b"\x00\x00", 1))
    with pytest.raises(OSError):
        replay(output, study=study, exercise=True, resume=True)
    path.write_bytes(previous)
    receipt = replay(output, study=study, exercise=True, resume=True)
    record = receipt["studies"][study + "/smoke"]
    assert record["interrupted_or_resumed"] == record["fits"]
    assert path.read_bytes() == previous
    assert read(output / "complete.json") == receipt
    deployment = tmp_path / "stripped"
    result = export(output, deployment, study, "smoke")
    assert len(result) == len(Study(study).plan()["systems"])
    assert result == read(deployment / "manifest.json")

    def inputs_only(self, stage, part):
        assert stage == "smoke" and part == "inputs"
        return data(self, stage, part)

    # No optimizer files, future labels or adjacent manifest are needed once exported.
    with monkeypatch.context() as m:
        m.setattr(Study, "data", inputs_only)
        (deployment / "manifest.json").write_text("not trusted", encoding="ascii")
        receipt = verify(deployment, Study(study), "smoke", result)
        assert receipt["matched_panels"] == sum(item["panels"] for item in result.values())
        diagnostic = compare(deployment, Study(study), "smoke", result, path.parent)
        assert diagnostic.keys() == result.keys()
        assert all(row["exact"] for row in diagnostic.values())
        first = next(deployment.glob("*.pt"))
        first.write_bytes(b"changed")
        with pytest.raises(ValueError, match="unrecognized weight file"):
            verify(deployment, Study(study), "smoke", result)
        first.rename(first.with_suffix(".removed"))
        with pytest.raises(ValueError, match="complete plain model grid"):
            verify(deployment, Study(study), "smoke", result)
    with pytest.raises(FileExistsError):
        export(output, deployment, study, "smoke")
    with pytest.raises(ValueError, match="already complete"):
        replay(output, study=study, exercise=True, resume=True)
    with pytest.raises(FileExistsError):
        replay(output, study=study)


def test_smoke_cannot_be_reported_as_strict(tmp_path):
    with pytest.raises(ValueError):
        replay(tmp_path, strict=True)
