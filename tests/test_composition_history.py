"""The public commit audit is optional in a shallow clone. Test its rules with local data."""

import pytest

from examples import audit_composition_commits as history


def test_freezes_can_share_a_commit_but_cannot_be_reordered():
    order = {"preregister": 1, "fitted": 2, "scores": 3}
    history.ordered(["preregister", "preregister", "fitted", "scores"], order)
    with pytest.raises(ValueError, match="order"):
        history.ordered(["preregister", "scores", "fitted"], order)
    with pytest.raises(ValueError, match="lineage"):
        history.ordered(["preregister", "other"], order)


def test_history_catches_a_removed_and_reintroduced_score(monkeypatch):
    table = {"confirm/analysis.json": b"sha", "confirm/per_seed.csv": b"sha2"}
    monkeypatch.setattr(history, "tree", lambda commit: table)
    monkeypatch.setattr(history, "git", lambda *args: b"publish\n")
    assert history.first("publish", "confirm", table) == 2
    with pytest.raises(ValueError, match="per_seed"):
        history.first("publish", "confirm", {**table, "confirm/per_seed.csv": b"changed"})
    with pytest.raises(ValueError, match="analysis"):
        history.first("publish", "confirm", {})
    monkeypatch.setattr(history, "git", lambda *args: b"earlier\npublish\n")
    with pytest.raises(ValueError, match="earlier"):
        history.first("publish", "confirm", table)
