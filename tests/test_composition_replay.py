"""Interruption of a whole research sweep, including post-training inference."""

import pytest

from blackstar.composition import proof_score
from examples.replay_composition import read, replay


def test_interrupted_prediction_continues_from_saved_unit(tmp_path, monkeypatch):
    dest = tmp_path / "run"
    called = []
    infer = proof_score.infer

    def interrupt(locked, data, name):
        called.append(name)
        if len(called) == 2:
            raise InterruptedError
        return infer(locked, data, name)

    monkeypatch.setattr(proof_score, "infer", interrupt)
    with pytest.raises(InterruptedError):
        replay(dest, "proof", exercise=True)
    first = dest / "proof/predictions-smoke" / f"{called[0]}.json.gz"
    before = first.read_bytes()
    assert not (dest / "complete.json").exists()
    with pytest.raises(ValueError, match="incompatible"):
        replay(dest, "proof", resume=True)
    result = replay(dest, "proof", resume=True, exercise=True)
    assert read(dest / "complete.json") == result
    assert first.read_bytes() == before
    assert called.count(called[0]) == 1 and called[1] == called[2]
    assert read(dest / "proof/sealed/smoke/training.json.gz")[0]["resumed"]
    with pytest.raises(ValueError, match="already complete"):
        replay(dest, "proof", resume=True, exercise=True)
    with pytest.raises(FileExistsError):
        replay(dest, "proof")


def test_replay_scopes_and_geodesic_digest(tmp_path):
    for options in ({"study": "other"}, {"stage": "all"}, {"strict": True}):
        with pytest.raises(ValueError):
            replay(tmp_path / "invalid", **options)
    result = replay(tmp_path / "run", "manifold")
    report = read(tmp_path / "run/manifold/sealed/smoke/analysis.json")
    assert result["manifold"]["smoke"]["score_sha256"] == report["score_sha256"]
